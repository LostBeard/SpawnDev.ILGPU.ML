using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.UnitTesting;
using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using System.Text;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A desktop download against a local server that keeps the connection open and stops sending: right after the headers (what the gate of 5.8.86 met on
    /// 2026-12-26: ten minutes without a byte), half way through the file, and for good. The first two must end with the right file, the second one going on
    /// from the bytes it has; the third must fail in bounded time and say why. A line that is slow and moves is left alone, and a caller's cancellation in a
    /// silent body ends it at once, as a cancellation. Desktop only (the browser cannot listen); runs once, on the CPU lane.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ModelDownload_Desktop_AHostThatStopsSending_IsAskedAgain() => await RunTest(async accelerator =>
    {
        if (OperatingSystem.IsBrowser()) throw new UnsupportedTestException("the browser cannot run a local server");
        if (accelerator.AcceleratorType != AcceleratorType.CPU) throw new UnsupportedTestException("host-only test: runs on the CPU lane");
        const int N = 3_000_000;
        var data = new byte[N]; new Random(5886).NextBytes(data);
        var listener = new TcpListener(IPAddress.Loopback, 0); listener.Start(); int port = ((IPEndPoint)listener.LocalEndpoint).Port;
        string mode = "good"; var froms = new List<long>(); using var stop = new CancellationTokenSource();
        async Task Serve(TcpClient client)
        {
            using var c = client; var ns = c.GetStream(); var reader = new StreamReader(ns, Encoding.ASCII, false, 1024, leaveOpen: true); long from = 0; string? line;
            while (!string.IsNullOrEmpty(line = await reader.ReadLineAsync()))
                if (line.StartsWith("Range: bytes=", StringComparison.OrdinalIgnoreCase)) from = long.Parse(line["Range: bytes=".Length..].Split('-')[0]);
            int k; string m = mode; lock (froms) { froms.Add(from); k = froms.Count; }
            int left = (int)(N - from);
            await ns.WriteAsync(Encoding.ASCII.GetBytes((from > 0 ? $"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {from}-{N - 1}/{N}\r\n" : "HTTP/1.1 200 OK\r\n") + $"Content-Length: {left}\r\nETag: \"a\"\r\nConnection: close\r\n\r\n")); await ns.FlushAsync();
            int send = m switch { "headers" when k == 1 => 0, "half" when k == 1 => N / 2, "never" => 0, _ => left };
            if (m == "slow")       // six parts with a pause below the limit between them: longer than the limit altogether
                for (int i = 0; i < 6; i++) { await Task.Delay(400, stop.Token); int at = left / 6 * i, n = i == 5 ? left - at : left / 6; await ns.WriteAsync(data.AsMemory((int)from + at, n)); await ns.FlushAsync(); }
            else if (send > 0) { await ns.WriteAsync(data.AsMemory((int)from, send)); await ns.FlushAsync(); }
            if (send < left) await Task.Delay(Timeout.Infinite, stop.Token);
        }
        _ = Task.Run(async () =>
        {
            while (!stop.IsCancellationRequested)
            {
                TcpClient client; try { client = await listener.AcceptTcpClientAsync(stop.Token); } catch { break; }
                _ = Task.Run(async () => { try { await Serve(client); } catch { /* the client hung up, or the test is over */ } });
            }
        });
        var dir = Path.Combine(AppContext.BaseDirectory, "_stalled-download-" + Guid.NewGuid().ToString("N")[..8]); var notes = new List<string>();
        // every request goes to the local server; no limit of the client's own, as with an application that loads large models
        using var http = new HttpClient(new ToLocalServer(port)) { Timeout = Timeout.InfiniteTimeSpan }; var delayWas = ModelDownloadRetry.Delay; ModelDownloadRetry.Delay = _ => TimeSpan.FromMilliseconds(20);
        try
        {
            async Task<(byte[]? Got, Exception? Error, long[] Froms, double Ms)> Load(string m, CancellationToken ct = default)
            {
                mode = m; lock (froms) froms.Clear();
                var source = new HttpClientModelSource(http, new FileModelStore(Path.Combine(dir, m + (ct.CanBeCanceled ? "-cancelled" : "")))) { StallTimeout = TimeSpan.FromSeconds(1), Revision = "stall-test" };
                var sw = Stopwatch.StartNew(); byte[]? got = null; Exception? error = null;
                // the outer limit is the test's: without the guard the download never ends
                try { got = await source.FetchBytesAsync("no-host-knows-this/model", "weights.bin", ct).WaitAsync(TimeSpan.FromSeconds(20)); } catch (Exception ex) { error = ex; }
                double ms = sw.Elapsed.TotalMilliseconds; long[] asked; lock (froms) asked = froms.ToArray();
                notes.Add($"{m}{(ct.CanBeCanceled ? " cancelled" : "")}: {(got != null ? got.AsSpan().SequenceEqual(data) ? "right bytes" : "WRONG bytes" : error!.GetType().Name)} after {ms:F0} ms, asked from {string.Join(", ", asked)}");
                return (got, error, asked, ms);
            }
            void Check(bool right, string what) { if (!right) throw new Exception($"{what} | {string.Join(" | ", notes)}"); }
            bool Same(byte[]? got) => got != null && got.AsSpan().SequenceEqual(data);

            var good = await Load("good"); Check(Same(good.Got) && good.Froms.Length == 1, "a plain download");
            var slow = await Load("slow"); Check(Same(slow.Got) && slow.Froms.Length == 1 && slow.Ms > 2000, "a slow line that moves was taken for a broken one");
            var headers = await Load("headers"); Check(Same(headers.Got) && headers.Froms is [0, 0], "silent after the headers");
            var half = await Load("half"); Check(Same(half.Got) && half.Froms is [0, N / 2], "silent half way: it must go on from the bytes it has");
            var never = await Load("never"); Check(never.Error is IOException { InnerException: TimeoutException } && never.Froms.Length == ModelDownloadRetry.MaxAttemptsWithoutProgress, "a host that never sends must end in an error that says so");
            using var cancel = new CancellationTokenSource(300);
            var cancelled = await Load("never", cancel.Token); Check(cancelled.Error is OperationCanceledException && cancelled.Froms.Length == 1 && cancelled.Ms < 900, "a caller's cancellation is not a stall");
        }
        finally { ModelDownloadRetry.Delay = delayWas; stop.Cancel(); listener.Stop(); try { Directory.Delete(dir, true); } catch { } }
        var report = string.Join(" | ", notes); Console.WriteLine("[DownloadStall] " + report); return report;
    });

    /// <summary>Sends every request to 127.0.0.1, whatever host it names.</summary>
    private sealed class ToLocalServer(int port) : DelegatingHandler(new HttpClientHandler())
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            request.RequestUri = new Uri($"http://127.0.0.1:{port}{request.RequestUri!.AbsolutePath}"); return base.SendAsync(request, cancellationToken);
        }
    }
}
