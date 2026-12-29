using System.Security.Cryptography;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // 1,364,064 bytes. Hugging Face publishes a sha256 for it; for smaller files of that repository, and for tokenizer.json of the other download tests, it does not
    private static readonly string CheckedUrl = HuggingFaceClient.GetDownloadUrl("mradermacher/TinyStories-656K-GGUF", "TinyStories-656K.f16.gguf");

    /// <summary>
    /// <see cref="HttpModelDownloader.CheckDownloads"/>: a browser download is held against the published sha256 while it arrives, with real downloads. Whole: checked, and its id recorded. One byte changed on the way: removed, with
    /// an error that names both hashes, also when the byte came before a break and the download went on later. A break at any place: the hash goes on with the kept states. No worker, or nothing published: the file stays and is
    /// "not checked", even if it is damaged, because nothing has proven that. (Lore, 2026-12-27; Worf's wish)
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task<string> HttpModelDownloader_ADownloadIsHeldAgainstItsPublishedHash() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime(); var notes = new List<string>(); var delayWas = ModelDownloadRetry.Delay; int maxWas = ModelDownloadRetry.MaxAttemptsWithoutProgress; bool checkWas = HttpModelDownloader.CheckDownloads;
        string key = OpfsModelCache.UrlToCacheKey(CheckedUrl) + ".checked"; const string Dir = "ilgpu-ml-test-check"; OpfsModelCache? cache = null;
        // each case with a cache object of its own, as another page has it
        async Task<OpfsModelCache> NewAsync(bool segmented = true)
        {
            cache?.Dispose(); cache = new OpfsModelCache(js) { CacheDirectoryName = Dir, PartBytes = 256 * 1024 };
            if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
            cache.Downloader.MinSegmentBytes = 64 * 1024; cache.Downloader.SegmentBytes = 128 * 1024; cache.Downloader.UseSegmentedDownload = segmented; cache.Downloader.WriteBufferSize = 100_000;
            return cache;
        }
        async Task<byte[]> GetAsync(OpfsModelCache c, string url, string k)
        {
            await using var s = await c.OpenOrDownloadAsync(url, k); var bytes = new byte[s.Length]; s.Position = 0; await s.ReadExactlyAsync(bytes); return bytes;
        }
        void Checked(OpfsModelCache c, string sha, string what)
        {
            if (c.Downloader.LastCheckedSha256 != sha) throw new Exception($"{what}: not checked ({c.Downloader.LastNotChecked ?? "no reason"}), or as {c.Downloader.LastCheckedSha256}, not {sha}");
        }
        async Task DamagedAsync(OpfsModelCache c, string sha, string what)
        {
            try { await using var s = await c.OpenOrDownloadAsync(CheckedUrl, key); }
            catch (ModelDamagedException ex)
            {
                if (!ex.Message.Contains(sha)) throw new Exception($"{what}: the error does not name the published hash: {ex.Message}");
                if ((await c.GetStateAsync(key)).Exists) throw new Exception($"{what}: the damaged file is still there");
                return;
            }
            throw new Exception($"{what}: a damaged file was taken");
        }
        try
        {
            ModelDownloadRetry.Delay = _ => TimeSpan.FromMilliseconds(20);
            HttpModelDownloader.CheckDownloads = false;
            var c = await NewAsync(); await c.RemoveAsync(key);
            var full = await GetAsync(c, CheckedUrl, key); long total = full.Length, middle = total / 2; string sha = Convert.ToHexStringLower(SHA256.HashData(full));
            if (total < 1024 * 1024) throw new Exception($"setup: the test file is {total} bytes; the test needs several parts");
            if (c.Downloader.LastCheckedSha256 != null) throw new Exception("checked although it is off");
            HttpModelDownloader.CheckDownloads = true;

            foreach (bool segmented in new[] { true, false })
            {
                string how = segmented ? "in segments" : "as one stream";
                c = await NewAsync(segmented); await c.RemoveAsync(key);
                if (!(await GetAsync(c, CheckedUrl, key)).AsSpan().SequenceEqual(full)) throw new Exception($"{how}: other bytes");
                Checked(c, sha, how);
                if ((await c.GetContentIdAsync(key))?.Sha256 != sha) throw new Exception($"{how}: the id was not recorded");
                if ((await c.GetHashStatesAsync(key)).Count != 0) throw new Exception($"{how}: a finished entry still has hash states");
            }
            notes.Add($"{total:N0} bytes checked in segments and as one stream");

            // one byte on the way
            int changed = 0;
            void Damage(string k, long start, Uint8Array part) { if (k == key && start <= middle && middle < start + part.Length) { part[middle - start] ^= 1; changed++; } }
            c = await NewAsync(); await c.RemoveAsync(key); HttpModelDownloader.DamagePart = Damage;
            await DamagedAsync(c, sha, "one byte changed");
            if (changed != 1) throw new Exception($"setup: {changed} bytes were changed");
            HttpModelDownloader.DamagePart = null; notes.Add("one changed byte: removed");

            // breaks: the connection drops once, the hash goes on from the states
            foreach (double at in new[] { .2, .55, .9 })
            {
                c = await NewAsync(); await c.RemoveAsync(key); int dropped = 0;
                HttpModelDownloader.InjectFetchFailure = (k, start) => k == key && start >= total * at && Interlocked.Increment(ref dropped) == 1 ? "TypeError: Failed to fetch" : null;
                if (!(await GetAsync(c, CheckedUrl, key)).AsSpan().SequenceEqual(full)) throw new Exception($"a drop at {at}: other bytes");
                HttpModelDownloader.InjectFetchFailure = null;
                if (dropped < 1) throw new Exception("setup: no connection dropped");
                Checked(c, sha, $"a drop at {at:P0}");
            }
            notes.Add("three dropped connections: checked");

            // given up past the middle, and gone on by another page: with the damage before the break, and without
            ModelDownloadRetry.MaxAttemptsWithoutProgress = 1;
            async Task<int> BreakOffAsync(OpfsModelCache first)
            {
                await first.RemoveAsync(key); HttpModelDownloader.InjectFetchFailure = (k, start) => k == key && start >= total * .8 ? "TypeError: Failed to fetch" : null;
                try { await using var s = await first.OpenOrDownloadAsync(CheckedUrl, key); throw new Exception("setup: the download was not broken off"); }
                catch (Exception ex) when (ex.Message.Contains("Failed to fetch")) { }
                HttpModelDownloader.InjectFetchFailure = null;
                var st = await first.GetStateAsync(key); if (st.Complete || st.BytesWritten <= middle) throw new Exception($"setup: {st.BytesWritten} bytes are stored");
                return (await first.GetHashStatesAsync(key)).Count;
            }
            c = await NewAsync(); int states = await BreakOffAsync(c); if (states == 0) throw new Exception("no hash state was kept");
            c = await NewAsync(); if (!(await GetAsync(c, CheckedUrl, key)).AsSpan().SequenceEqual(full)) throw new Exception("gone on: other bytes");
            Checked(c, sha, "gone on in another page");
            if (c.Downloader.LastDownloadBytes >= total) throw new Exception("it began anew instead of going on");
            c = await NewAsync(); HttpModelDownloader.DamagePart = Damage; changed = 0; await BreakOffAsync(c); HttpModelDownloader.DamagePart = null; if (changed == 0) throw new Exception("setup: nothing was changed before the break");
            c = await NewAsync(); await DamagedAsync(c, sha, "damaged before the break"); notes.Add($"broken off with {states} states and gone on: checked; damaged before the break: removed");

            // a page that is ended in the middle loses the part it was writing, and the newest states with it: they stand for more than is stored, and must not be used. (A connection that breaks does not do that: the part is closed.)
            c = await NewAsync(); await BreakOffAsync(c); long held = (await c.GetStateAsync(key)).BytesWritten;
            using (var navigator = js.Get<Navigator>("navigator")) using (var storage = navigator.Storage) using (var root = await storage.GetDirectory()) using (var dir = await root.GetDirectoryHandle(Dir)) using (var parts = await dir.GetDirectoryHandle(key + ".parts"))
                await parts.RemoveEntry(((held - 1) / (256 * 1024)).ToString("D6"));
            c = await NewAsync(); long left = (await c.GetStateAsync(key)).BytesWritten, newest = (await c.GetHashStatesAsync(key)).Max(SpawnDev.SpawnJS.Toolbox.Sha256Worker.LengthOf);
            if (left <= 0 || left >= newest) throw new Exception($"setup: {left} bytes are stored and the newest state stands for {newest}");
            if (!(await GetAsync(c, CheckedUrl, key)).AsSpan().SequenceEqual(full)) throw new Exception("after a lost part: other bytes");
            Checked(c, sha, "after a lost part"); notes.Add($"a lost part ({left:N0} stored, a state for {newest:N0}): checked");

            // a partial download of an older version has no states: what is there is hashed first
            c = await NewAsync(); HttpModelDownloader.CheckDownloads = false; if (await BreakOffAsync(c) != 0) throw new Exception("setup: states although it is off");
            HttpModelDownloader.CheckDownloads = true; c = await NewAsync(); await GetAsync(c, CheckedUrl, key); Checked(c, sha, "a partial download without states"); notes.Add("without states: hashed from the store");

            // a page that is ended when the file is stored and not compared yet: the next one compares it before it is opened (Tuvok found the gap by reading, 2026-12-27)
            async Task EndedAsync(bool damaged)
            {
                c = await NewAsync(); await c.RemoveAsync(key); HttpModelDownloader.DamagePart = damaged ? Damage : null; HttpModelDownloader.BeforeCompare = k => { if (k == key) throw new InvalidOperationException("the page is ended"); };
                try { await using var s = await c.OpenOrDownloadAsync(CheckedUrl, key); throw new Exception("setup: the page was not ended"); } catch (Exception ex) when (ex.Message.Contains("the page is ended")) { }
                HttpModelDownloader.BeforeCompare = null; HttpModelDownloader.DamagePart = null; c = await NewAsync();
                if (!(await c.GetStateAsync(key)).Complete) throw new Exception("setup: the entry is not complete");
                var kept = await c.GetUncomparedAsync(key); if (kept is not { Length: 64 } || (kept == sha) == damaged) throw new Exception($"the hash that was not compared is not kept: {kept ?? "none"}");
            }
            await EndedAsync(damaged: true); await DamagedAsync(c, sha, "damaged, and the page ended before the comparison");
            await EndedAsync(damaged: false); if (!(await GetAsync(c, CheckedUrl, key)).AsSpan().SequenceEqual(full)) throw new Exception("compared later: other bytes");
            Checked(c, sha, "compared at the next open"); if (c.Downloader.LastDownloadBytes != 0) throw new Exception("compared at the next open: it was loaded again");
            if (await c.GetUncomparedAsync(key) != null || (await c.GetContentIdAsync(key))?.Sha256 != sha) throw new Exception("compared at the next open: that is not recorded");
            // compared once, and not at every open; and with the check off nothing is asked
            c = await NewAsync(); await GetAsync(c, CheckedUrl, key); if (c.Downloader.LastCheckedSha256 != null) throw new Exception("a compared file is compared again");
            // the site does not answer: the model opens all the same, and stays "not compared" until it does
            string checkedFileRepo = HttpModelDownloader.HuggingFaceFileOf(CheckedUrl)!.Value.Repo;
            await EndedAsync(damaged: true); var waits = HttpModelDownloader.CompareLaterWaits;
            try
            {
                HttpModelDownloader.CompareLaterWaits = TimeSpan.Zero; var checkedFile = HttpModelDownloader.HuggingFaceFileOf(CheckedUrl)!.Value; ModelsHost.AskAgain(checkedFile.Repo, checkedFile.Revision);
                if ((await GetAsync(c, CheckedUrl, key)).AsSpan().SequenceEqual(full)) throw new Exception("setup: nothing was changed");
                if (c.Downloader.LastNotChecked == null || await c.GetUncomparedAsync(key) == null) throw new Exception("no answer: that it was not compared is forgotten");
            }
            finally { HttpModelDownloader.CompareLaterWaits = waits; }
            c = await NewAsync(); await DamagedAsync(c, sha, "damaged, and compared when the site answers again");
            // no answer right after the download: the file's own hash becomes its id, and it stays "not compared" all the same
            string repo = checkedFileRepo; NobodyAnswers(repo);
            try
            {
                c = await NewAsync(); await c.RemoveAsync(key); if (!(await GetAsync(c, CheckedUrl, key)).AsSpan().SequenceEqual(full)) throw new Exception("no answer after the download: other bytes");
                if (c.Downloader.LastCheckedSha256 != null || await c.GetUncomparedAsync(key) != sha) throw new Exception($"no answer after the download: that it was not compared is forgotten ({await c.GetUncomparedAsync(key) ?? "nothing"})");
            }
            finally { ModelsHost.AskAgain(repo, "main"); }
            c = await NewAsync(); await GetAsync(c, CheckedUrl, key); Checked(c, sha, "compared once somebody answered"); if (await c.GetUncomparedAsync(key) != null) throw new Exception("compared, and still marked");
            notes.Add("page ended before the comparison: compared at the next open, damaged removed, whole kept without loading it again; no answer: opened, and compared later");

            // no worker: nothing is proven, so even a damaged file stays
            c = await NewAsync(); await c.RemoveAsync(key); using (var worker = js.Get<Function>("Worker"))
                try
                {
                    js.CallVoid("eval", "globalThis.Worker = class { constructor() { throw new Error('forbidden'); } }"); HttpModelDownloader.DamagePart = Damage;
                    if ((await GetAsync(c, CheckedUrl, key)).AsSpan().SequenceEqual(full)) throw new Exception("setup: nothing was changed");
                    if (c.Downloader.LastCheckedSha256 != null || c.Downloader.LastNotChecked == null) throw new Exception("without a worker it says that it was checked");
                }
                finally { js.Set("Worker", worker); HttpModelDownloader.DamagePart = null; }
            notes.Add($"no worker: kept, '{c.Downloader.LastNotChecked}'"); await c.RemoveAsync(key);

            // a small git file: nobody publishes a sha256 for it
            string small = HuggingFaceClient.GetDownloadUrl("Xenova/distilgpt2", "config.json"), smallKey = OpfsModelCache.UrlToCacheKey(small) + ".checked";
            await c.RemoveAsync(smallKey); await GetAsync(c, small, smallKey); if (c.Downloader.LastNotChecked == null) throw new Exception("a file without a published sha256 says that it was checked");
            notes.Add($"config.json: kept, '{c.Downloader.LastNotChecked}'"); await c.RemoveAsync(smallKey);
        }
        finally
        {
            HttpModelDownloader.InjectFetchFailure = null; HttpModelDownloader.DamagePart = null; HttpModelDownloader.BeforeCompare = null; HttpModelDownloader.CheckDownloads = checkWas; ModelDownloadRetry.Delay = delayWas; ModelDownloadRetry.MaxAttemptsWithoutProgress = maxWas;
            if (cache != null) { try { await cache.RemoveAsync(key); } catch { /* the next run removes it */ } cache.Dispose(); }
        }
        var line = string.Join("; ", notes); Console.WriteLine("[DownloadCheck] " + line); return line;
    });

    /// <summary>
    /// Two tabs want the same file while downloads are checked (two cache objects, as two pages have them; the browser's lock on the entry is between them). One loads and checks it, the other waits and takes what is stored. When it
    /// arrives damaged in the first tab, that one fails and the file goes; the second tab then loads it itself and gets a whole one: it never sees the damaged bytes. (Lore, 2026-12-27)
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> HttpModelDownloader_TwoTabsAndACheckedDownload() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime(); bool was = HttpModelDownloader.CheckDownloads; string key = OpfsModelCache.UrlToCacheKey(CheckedUrl) + ".tabs"; const string Dir = "ilgpu-ml-test-check-tabs";
        OpfsModelCache Tab() { var c = new OpfsModelCache(js) { CacheDirectoryName = Dir, PartBytes = 256 * 1024 }; c.Downloader.MinSegmentBytes = 64 * 1024; c.Downloader.SegmentBytes = 128 * 1024; return c; }
        using var one = Tab(); using var two = Tab(); if (!await one.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        async Task<string> HashAsync(Task<Stream> open) { await using var s = await open; var b = new byte[s.Length]; s.Position = 0; await s.ReadExactlyAsync(b); return Convert.ToHexStringLower(SHA256.HashData(b)); }
        try
        {
            HttpModelDownloader.CheckDownloads = true; await one.RemoveAsync(key);
            var a = HashAsync(one.OpenOrDownloadAsync(CheckedUrl, key)); var b = HashAsync(two.OpenOrDownloadAsync(CheckedUrl, key)); string sha = await a;
            if (await b != sha) throw new Exception("the two tabs have other bytes");
            var (first, second) = (one.Downloader, two.Downloader); if (first.LastDownloadBytes == 0) (first, second) = (second, first);
            if (first.LastCheckedSha256 != sha) throw new Exception($"the tab that loaded it did not check it: {first.LastNotChecked}");
            if (second.LastDownloadBytes != 0 || second.LastCheckedSha256 != null) throw new Exception($"the other tab fetched {second.LastDownloadBytes} bytes, checked {second.LastCheckedSha256}");
            if ((await two.GetContentIdAsync(key))?.Sha256 != sha) throw new Exception("the other tab does not see the recorded id");

            // damaged on its way into the first tab only
            await one.RemoveAsync(key); int changed = 0;
            HttpModelDownloader.DamagePart = (k, start, part) => { if (k == key && start > 300_000 && Interlocked.Increment(ref changed) == 1) part[5] ^= 1; };
            var bad = one.OpenOrDownloadAsync(CheckedUrl, key); await Task.Delay(1); var good = HashAsync(two.OpenOrDownloadAsync(CheckedUrl, key)); int failed = 0;
            try { await using var s = await bad; } catch (ModelDamagedException) { failed++; }
            try { if (await good != sha) throw new Exception("a tab was given damaged bytes"); } catch (ModelDamagedException) { failed++; }
            if (changed == 0) throw new Exception("setup: nothing was changed"); if (failed != 1) throw new Exception($"{failed} tabs were told of the one damaged download");
            if ((await one.GetContentIdAsync(key))?.Sha256 != sha) throw new Exception("what is stored in the end is not the checked file");
            return "one tab loads and checks, the other takes it; damaged for one, whole for the other";
        }
        finally { HttpModelDownloader.DamagePart = null; HttpModelDownloader.CheckDownloads = was; try { await one.RemoveAsync(key); } catch { /* the next run removes it */ } }
    });
}
