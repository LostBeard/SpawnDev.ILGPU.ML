using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// What <see cref="HttpModelDownloader.CheckDownloads"/> costs a real download: a file of 386 MB, by turns without and with the check, twice each. HeavyModel, so only when it is asked for: 1.5 GB of traffic. It fails when a
    /// checked download is not checked, not for its speed, which depends on the line. (Lore, 2026-12-27)
    /// </summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel")]
    public async Task<string> HttpModelDownloader_WhatTheCheckCosts() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime(); bool was = HttpModelDownloader.CheckDownloads; var seen = new List<string>();
        string url = HuggingFaceClient.GetDownloadUrl("HuggingFaceTB/SmolLM2-360M-Instruct-GGUF", "smollm2-360m-instruct-q8_0.gguf"), key = OpfsModelCache.UrlToCacheKey(url) + ".cost";
        using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-cost" }; if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        try
        {
            foreach (bool check in new[] { false, true, true, false })
            {
                await cache.RemoveAsync(key); HttpModelDownloader.CheckDownloads = check; long t = System.Diagnostics.Stopwatch.GetTimestamp(), bytes;
                await using (var s = await cache.OpenOrDownloadAsync(url, key)) bytes = s.Length;
                double seconds = System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalSeconds;
                if (check && cache.Downloader.LastCheckedSha256 == null) throw new Exception($"not checked: {cache.Downloader.LastNotChecked}");
                seen.Add($"{(check ? "checked" : "unchecked")} {seconds:F1} s ({bytes / 1e6 / seconds:F0} MB/s)"); Console.WriteLine($"[DownloadCost] {seen[^1]}");
            }
        }
        finally { HttpModelDownloader.CheckDownloads = was; await cache.RemoveAsync(key); }
        return string.Join("; ", seen);
    });
}
