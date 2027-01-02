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

    /// <summary>
    /// A File without a handle as an entry of the cache (<see cref="OpfsModelCache.LinkForThisVisitAsync"/>), as Firefox and Safari give one for a chosen folder: read front to back, in ranges, over two files as of a split model, by the hash's way and by
    /// another cache object, without a request and without a byte in the browser's storage; no trim ends it; a file that is gone says so; removing, clearing and a lasting link in its place.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_AFileForThisVisit_IsReadWhereItIs() => await RunTest(async accelerator =>
    {
        const string Repo = UserFiles.Prefix + "77aa"; const int Size = 700_001, Second = 300_007;
        void Must(bool ok, string what) { if (!ok) throw new Exception(what); }
        async Task Refused(Func<Task> call, string what) { try { await call(); } catch (InvalidOperationException) { return; } throw new Exception(what); }
        using var cache = await RangeTestCache("ilgpu-ml-test-visit", 100_000); using var hub = new HubModelSource(cache, GetHttpClient());
        using var navigator = RequireBrowserRuntime().Get<Navigator>("navigator"); using var storage = navigator.Storage; using var root = await storage.GetDirectory();
        var bytes = new byte[Size + Second]; new Random(12).NextBytes(bytes);
        try
        {
            using var file = new SpawnDev.SpawnJS.JSObjects.File((IEnumerable<byte[]>)[bytes[..Size]], "model-1.gguf"); using var file2 = new SpawnDev.SpawnJS.JSObjects.File((IEnumerable<byte[]>)[bytes[Size..]], "model-2.gguf");
            string key = hub.CacheKey(Repo, "a/model-1.gguf"), key2 = hub.CacheKey(Repo, "a/model-2.gguf");
            await cache.PutAsync("own", new MemoryStream(bytes, 0, 1000)); long before = await cache.GetCacheSizeAsync();
            await Refused(() => cache.LinkForThisVisitAsync("own", file), "a link took the place of stored bytes");
            await cache.LinkForThisVisitAsync(key, file); await cache.LinkForThisVisitAsync(key2, file2); await cache.LinkForThisVisitAsync(key, file);       // again: the same
            Must(await cache.GetCacheSizeAsync() == before, "the link takes space in the cache"); Must(await cache.IsCompleteAsync(key) && await cache.CheckLinkAsync(key) == null && await cache.RequestLinkPermissionAsync(key), "the link is not there, or has a fault");
            var state = await cache.GetStateAsync(key); Must(state.Complete && state.BytesWritten == Size, $"state: {state}");
            var links = await cache.ListLinkedAsync(); Must(links.Count == 2 && links.All(l => l.ForThisVisit) && links.Single(l => l.Key == key) is { FileName: "model-1.gguf", SizeBytes: Size }, "listed: " + string.Join(", ", links));
            Must((await cache.ListAsync()).Single(e => e.Key == key2) is { SizeBytes: Second, Complete: true, LinkedFile: "model-2.gguf" }, "not in the list of all entries"); Must(await hub.GetSizeAsync(Repo, "a/model-1.gguf") == Size, "the hub knows another size");

            using (var other = new OpfsModelCache(RequireBrowserRuntime()) { CacheDirectoryName = cache.CacheDirectoryName, PartBytes = cache.PartBytes }) using (var otherHub = new HubModelSource(other, GetHttpClient()))
            {
                await using var s = await otherHub.OpenAsync(Repo, "a/model-1.gguf"); await using var s2 = await otherHub.OpenAsync(Repo, "a/model-2.gguf");
                var all = new MemoryStream(); await s.CopyToAsync(all); Must(all.ToArray().AsSpan().SequenceEqual(bytes.AsSpan(0, Size)), "other bytes front to back");
                long[] at = [Size - 72, 0, 99_990, 500_000]; using (var got = await ((IRangeReadStream)s).ReadRangesAsync(at, 72) ?? throw new Exception("no ranges"))
                    Must(got.ReadBytes().AsSpan().SequenceEqual(at.SelectMany(o => bytes.AsSpan((int)o, 72).ToArray()).ToArray()), "other bytes in ranges");
                var group = OpfsRangeGroup.Over([s, s2]) ?? throw new Exception("no reader over two Files"); long[] over = [Size - 30, Size + 5, 3, Size + Second - 9]; int[] counts = [100, 4000, 17, 9];
                using (var got = await group.ReadRangesAsync(over, counts, default) ?? throw new Exception("no ranges over two Files")) Must(got.ReadBytes().AsSpan().SequenceEqual(over.SelectMany((o, i) => bytes.AsSpan((int)o, counts[i]).ToArray()).ToArray()), "other bytes over two Files");
                await using var stored = await other.OpenCachedAsync("own") ?? throw new Exception("the stored entry is gone"); Must(OpfsRangeGroup.Over([s, stored]) == null, "a File and a handle in one reader");
                Must(await cache.UnlinkAsync(key2) && !await other.IsCompleteAsync(key2) && await group.ReadRangesAsync(over, counts, default) == null, "the link outlives its end");
                s2.Position = 0; var rest = new MemoryStream(); await s2.CopyToAsync(rest); Must(rest.Length == Second, "an open stream ended with the link");
            }
            using (var part = await cache.ReadStoredAsync(key, 123_456, 1000)) Must(part.ReadBytes().AsSpan().SequenceEqual(bytes.AsSpan(123_456, 1000)), "other bytes at the hash's way");
            Must(await cache.ComputeSha256Async(key) == Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(bytes.AsSpan(0, Size))).ToLowerInvariant(), "another sha256");
            await cache.TrimAsync(0); Must(await cache.IsCompleteAsync(key) && !await cache.IsCompleteAsync("own"), "a trim to nothing: the link has to stay, the stored file to go");
            await Refused(async () => await (await cache.OpenWriteAsync(key, 0)).DisposeAsync(), "a download writes over a link");

            // a file of the disk that is deleted after it was chosen
            using var folder = await root.GetDirectoryHandle("ilgpu-ml-test-visit-folder", create: true); using var handle = await folder.GetFileHandle("gone.gguf", create: true);
            await using (var w = await OPFSFileWriter.Create(folder, "gone.gguf")) { using var js = new Uint8Array(bytes); await w.Write(js, 0); await w.CloseAsync(); }
            using (var disk = await handle.GetFile()) await cache.LinkForThisVisitAsync("gone", disk);
            await using (var s = await cache.OpenCachedAsync("gone") ?? throw new Exception("not linked")) Must(s.Length == bytes.Length, "another size from the disk");
            await cache.LinkAsync("gone", handle); Must((await cache.ListLinkedAsync()).Single(l => l.Key == "gone") is { ForThisVisit: false }, "a lasting link does not take the place of one for the visit");
            await Refused(async () => { using var disk = await handle.GetFile(); await cache.LinkForThisVisitAsync("gone", disk); }, "a link for the visit hides a lasting one");
            await cache.UnlinkAsync("gone"); using (var disk = await handle.GetFile()) await cache.LinkForThisVisitAsync("gone", disk);
            await folder.RemoveEntry("gone.gguf");
            try { (await cache.OpenCachedAsync("gone"))?.Dispose(); throw new Exception("a deleted file opens"); } catch (ModelLinkException e) { Must(e.InnerException == null && await cache.CheckLinkAsync("gone") == e.Fault, "two kinds of fault for one file"); }

            await cache.ClearAllAsync(); Must((await cache.ListAsync()).Count == 0 && await cache.OpenCachedAsync(key) == null, "links outlive ClearAllAsync"); Must(file.Size == Size, "the user's file was touched");
        }
        finally { await cache.ClearAllAsync(); try { await root.RemoveEntry("ilgpu-ml-test-visit-folder", recursive: true); } catch { /* the next run begins with it */ } }
    });
}
