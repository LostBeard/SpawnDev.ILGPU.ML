using System.IO;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A session build that fails part-way through its weight upload must leave the accelerator usable (12-15, Lore: SpawnGen on a BrowserStack Mac,
    /// a model stream failed mid-load and the NEXT load on the page failed at once with "ilgpuWebGPUPlan.submitBatch: upload target ... is not held -
    /// it was disposed while a dispatch still referenced it"). SqueezeNet is streamed (tiny streamThreshold: the weights go through the chunked upload)
    /// from a stream that throws once a read passes half the file; the build must throw THAT error. Then a GC with finalizers (what the next load's
    /// build does) and a full load + classification of the same model on the same accelerator must work.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task CreateFromOnnxStream_AFailedLoad_LeavesTheAcceleratorUsable() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient();
        if (http == null) throw new UnsupportedTestException("HttpClient not available for this backend");
        var bytes = await http.GetByteArrayAsync("models/squeezenet/model.onnx");
        var (pixels, width, height) = await LoadCatImage(http);

        string? failure = null;
        using (var failing = new FailAfterStream(new MemoryStream(bytes, writable: false), bytes.Length / 2))
        {
            try { using var s = await InferenceSession.CreateFromOnnxStreamAsync(accelerator, failing, streamThreshold: 4096); }
            catch (Exception ex) { failure = ex.ToString(); }
        }
        if (failure == null) throw new Exception("the load from a stream that fails half-way succeeded: the test proves nothing");
        if (!failure.Contains(FailAfterStream.Message, StringComparison.Ordinal)) throw new Exception($"the failed load reported something else: {failure[..Math.Min(300, failure.Length)]}");

        // finalize anything the failed load abandoned. Browser .NET runs finalizers only when the page yields to the event loop (Data, 12-15: without
        // the yields GC.WaitForPendingFinalizers alone finalizes nothing there, and this test could not reproduce the failure)
        for (int round = 0; round < 3; round++) { GC.Collect(); GC.WaitForPendingFinalizers(); await Task.Delay(50); }

        using var ms = new MemoryStream(bytes, writable: false);
        using var session = await InferenceSession.CreateFromOnnxStreamAsync(accelerator, ms, streamThreshold: 4096);
        var res = await new ClassificationPipeline(session, accelerator).ClassifyAsync(pixels, width, height, 5);
        if (!res.Any()) throw new Exception("the load after a failed load classified nothing");
        Console.WriteLine($"[FailedLoad] the failed load threw the stream's error; the next load: {session.WeightCount} weights, {res.Count()} classes");
    });

    private sealed class FailAfterStream(Stream inner, long failAt) : Stream
    {
        public const string Message = "test: the weight stream failed part-way";
        private void Check(long end) { if (end > failAt) throw new IOException(Message); }
        public override int Read(byte[] buffer, int offset, int count) { Check(inner.Position + count); return inner.Read(buffer, offset, count); }
        public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken ct = default) { Check(inner.Position + buffer.Length); return await inner.ReadAsync(buffer, ct); }
        public override Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken ct) { Check(inner.Position + count); return inner.ReadAsync(buffer, offset, count, ct); }
        public override bool CanRead => true;
        public override bool CanSeek => true;
        public override bool CanWrite => false;
        public override long Length => inner.Length;
        public override long Position { get => inner.Position; set => inner.Position = value; }
        public override long Seek(long offset, SeekOrigin origin) => inner.Seek(offset, origin);
        public override void Flush() { }
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
        protected override void Dispose(bool disposing) { if (disposing) inner.Dispose(); base.Dispose(disposing); }
    }
}
