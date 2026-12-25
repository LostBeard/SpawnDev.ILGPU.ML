using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// <see cref="FetchRangeStream"/> on a file of 676 MB: small reads here and there ask for little more than themselves, reads that follow each other get longer and longer requests ahead of them, and every byte is the one a plain
    /// request gives. Before 2026-12-24 each of the ten jumps below asked for 64 MB.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task RangeReader_JumpsAskForLittle() => await RunTest(async accelerator =>
    {
        if (!OperatingSystem.IsBrowser()) throw new UnsupportedTestException("the browser's range reader");
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("network test: runs once, on the WebGPU lane");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); const string repo = "Qwen/Qwen2.5-0.5B-Instruct-GGUF", file = "qwen2.5-0.5b-instruct-q8_0.gguf";
        string url = HuggingFaceClient.GetDownloadUrl(repo, file); long size = await ModelsHost.ProbeSizeAsync(http, url); if (size < 600_000_000) throw new Exception($"{file}: {size} bytes");
        async Task<byte[]> Plain(long at, int count)
        {
            using var ask = new HttpRequestMessage(HttpMethod.Get, url); ask.Headers.Range = new(at, at + count - 1); using var answer = await http.SendAsync(ask); return await answer.Content.ReadAsByteArrayAsync();
        }
        static async Task<byte[]> Read(FetchRangeStream s, long at, int count) { s.Position = at; using var part = await s.ReadUint8ArrayAsync(count); return part.ReadBytes(); }
        void Same(byte[] got, byte[] want, string what) { if (!got.AsSpan().SequenceEqual(want)) throw new Exception($"{what}: {got.Length} bytes that are not the {want.Length} of a plain request"); }

        await using var here = new FetchRangeStream(url, size); var report = new List<string>();
        for (int i = 9; i >= 0; i--) { long at = 1000 + i * 60_000_000L; var got = await Read(here, at, 5000); if (i % 4 == 1) Same(got, await Plain(at, 5000), $"5,000 bytes from {at:N0} on"); }
        report.Add($"ten jumps: {here.BytesFetched:N0} bytes"); if (here.BytesFetched > 10 * 256 * 1024) throw new Exception($"ten reads of 5,000 bytes asked for {here.BytesFetched:N0}");

        await using var on = new FetchRangeStream(url, size) { ReadAhead = 1 << 20 }; const int step = 300_000, all = 12 * step; const long from = 50_000_123; var joined = new MemoryStream();
        for (int at = 0; at < all; at += step) joined.Write(await Read(on, from + at, step));
        Same(joined.ToArray(), await Plain(from, all), "twelve reads one after the other"); report.Add($"3.6 MB in a row: {on.BytesFetched:N0} bytes");
        if (on.BytesFetched < all + (1 << 20) || on.BytesFetched > all + 5 * (1 << 20)) throw new Exception($"{all:N0} bytes in a row asked for {on.BytesFetched:N0}: up to 4 MB ahead, and not nothing");

        long before = on.BytesFetched; Same(await Read(on, from, 5000), await Plain(from, 5000), "back at the start"); if (on.BytesFetched - before > 256 * 1024) throw new Exception($"a step back asked for {on.BytesFetched - before:N0}");
        before = on.BytesFetched; int large = 3 << 20; Same(await Read(on, 100_000_000, large), await Plain(100_000_000, large), "a read of three parts after a jump"); if (on.BytesFetched - before != large) throw new Exception($"a read of {large:N0} after a jump asked for {on.BytesFetched - before:N0}");
        Console.WriteLine("[RangeReader] " + string.Join("; ", report)); return string.Join("; ", report);
    });
}
