using System.IO;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A session build that fails part-way through its weight upload must leave the accelerator usable (12-15, Lore: SpawnGen on a BrowserStack Mac,
    /// a model stream failed mid-load and the NEXT load on the page failed at once with "ilgpuWebGPUPlan.submitBatch: upload target ... is not held -
    /// it was disposed while a dispatch still referenced it"). SqueezeNet is streamed (tiny streamThreshold: the weights go through the chunked upload)
    /// from a stream that throws inside a weight in the middle of the file; the build must throw THAT error. Then a GC with finalizers (what the next load's
    /// build does) and a full load + classification of the same model on the same accelerator must work.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task CreateFromOnnxStream_AFailedLoad_LeavesTheAcceleratorUsable() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient();
        if (http == null) throw new UnsupportedTestException("HttpClient not available for this backend");
        var bytes = await http.GetByteArrayAsync("models/squeezenet/model.onnx");
        var (pixels, width, height) = await LoadCatImage(http);

        // inside a weight the parser leaves in the stream (it reads up to 64 KB ahead): the build fails in the upload, not while it parses
        var parsed = await SpawnDev.ILGPU.ML.Onnx.OnnxParser.ParseFromStreamAsync(new MemoryStream(bytes, writable: false), 4096);
        long at = parsed.Graph.Initializers.Where(t => t.RawDataStreamOffset >= 0 && t.RawDataLength > 200_000).Select(t => t.RawDataStreamOffset + t.RawDataLength / 2).OrderBy(o => Math.Abs(o - bytes.Length / 2)).First();
        string? failure = null;
        using (var failing = new FailAtStream(new MemoryStream(bytes, writable: false), at))
        {
            try { using var s = await InferenceSession.CreateFromOnnxStreamAsync(accelerator, failing, streamThreshold: 4096); }
            catch (Exception ex) { failure = ex.ToString(); }
        }
        if (failure == null) throw new Exception("the load from a stream that fails half-way succeeded: the test proves nothing");
        if (!failure.Contains(FailAtStream.Message, StringComparison.Ordinal)) throw new Exception($"the failed load reported something else: {failure[..Math.Min(300, failure.Length)]}");

        // finalize anything the failed load abandoned. Browser .NET runs finalizers only when the page yields to the event loop (Data, 12-15: without
        // the yields GC.WaitForPendingFinalizers alone finalizes nothing there, and this test could not reproduce the failure)
        for (int round = 0; round < 3; round++) { GC.Collect(); GC.WaitForPendingFinalizers(); await Task.Delay(50); }

        using var ms = new MemoryStream(bytes, writable: false);
        using var session = await InferenceSession.CreateFromOnnxStreamAsync(accelerator, ms, streamThreshold: 4096);
        var res = await new ClassificationPipeline(session, accelerator).ClassifyAsync(pixels, width, height, 5);
        if (!res.Any()) throw new Exception("the load after a failed load classified nothing");
        Console.WriteLine($"[FailedLoad] the failed load threw the stream's error; the next load: {session.WeightCount} weights, {res.Count()} classes");
    });

    /// <summary>
    /// A load that ends inside a weight, with an earlier weight's conversion still queued, gives everything back: the buffer that was being filled too, which only the garbage collector knew (fp16, integer and bool weights are
    /// converted on the device from a temporary copy). Then the same model loads and computes Y = X + W + W2. And the two uploads this model does not take: fp32 stored as fp16, and a GGUF tensor's raw bytes.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task CreateFromOnnxStream_ALoadThatEndsInsideAWeight_GivesItsMemoryBack() => await RunTest(async accelerator =>
    {
        const int n = 200_000; var notes = new List<string>();
        async Task<long> Held() { await accelerator.SynchronizeAsync(); return accelerator.AllocatedDeviceBytes; }
        foreach (var (dtype, name, raw, value) in new (int, string, byte[], Func<int, float>)[]
        {
            (10, "fp16", Bytes16(Enumerable.Range(0, n).Select(i => BitConverter.HalfToUInt16Bits((System.Half)(i % 1000)))), i => i % 1000),
            (6, "int32", Enumerable.Range(0, n).SelectMany(i => BitConverter.GetBytes(i % 5000)).ToArray(), i => i % 5000),
            (9, "bool", Enumerable.Range(0, n).Select(i => (byte)(i % 3)).ToArray(), i => i % 3 != 0 ? 1 : 0),
        })
        {
            var model = AddModelWithInitializer(dtype, raw, n, twice: true);
            var w2 = (await SpawnDev.ILGPU.ML.Onnx.OnnxParser.ParseFromStreamAsync(new MemoryStream(model, writable: false), 4096)).Graph.Initializers.Single(t => t.Name == "W2");
            long before = await Held(); string? why = null;
            try { using var s = await InferenceSession.CreateFromOnnxStreamAsync(accelerator, new FailAtStream(new MemoryStream(model, writable: false), w2.RawDataStreamOffset + w2.RawDataLength / 2)); }
            catch (Exception ex) { why = ex.ToString(); }
            if (why?.Contains(FailAtStream.Message, StringComparison.Ordinal) != true) throw new Exception($"{name}: the load ended with {why ?? "a session"}: this tests nothing");
            long left = await Held() - before; notes.Add($"{name} {left}");
            if (left >= raw.Length / 2) throw new Exception($"{name}: {left} bytes are still on the device after a load that ended inside a weight of {raw.Length}");

            using var session = await InferenceSession.CreateFromOnnxStreamAsync(accelerator, new MemoryStream(model, writable: false));
            using var x = accelerator.Allocate1D(new float[n]);
            var y = (await session.RunAsync(new Dictionary<string, Tensor> { ["X"] = new Tensor(x.View, new[] { n }) }))["Y"];
            using var copy = accelerator.Allocate1D<float>(n); copy.View.CopyFrom(y.Data.SubView(0, n));
            var got = await copy.CopyToHostAsync<float>(0, n);
            for (int i = 0; i < n; i++) if (got[i] != 2 * value(i)) throw new Exception($"{name}: after the failed load Y[{i}] is {got[i]}, not {2 * value(i)}");
        }
        foreach (var (name, load) in new (string, Func<BufferPool, Stream, Task>)[]
        {
            ("fp32 as fp16", (pool, s) => pool.AllocateHalfWeightFromStreamAsync(s, 0, 4 * n, 1, new[] { n })),
            ("raw bytes", (pool, s) => pool.AllocateQuantizedBytesFromStreamAsync(s, 0, 4 * n)),
        })
        {
            long before = await Held(); string? why = null;
            using (var pool = new BufferPool(accelerator))
                try { await load(pool, new FailAtStream(new MemoryStream(new byte[4 * n], writable: false), 2 * n)); } catch (Exception ex) { why = ex.ToString(); }
            if (why?.Contains(FailAtStream.Message, StringComparison.Ordinal) != true) throw new Exception($"{name}: the read ended with {why ?? "a buffer"}: this tests nothing");
            long left = await Held() - before; notes.Add($"{name} {left}");
            if (left >= n) throw new Exception($"{name}: {left} bytes are still on the device after a read that failed");
        }
        Console.WriteLine($"[FailedLoad] {accelerator.AcceleratorType}: bytes left after a load that ended inside a weight: {string.Join(", ", notes)}");
    });

    /// <summary>Fails the read that covers byte <paramref name="failAt"/>.</summary>
    private sealed class FailAtStream(Stream inner, long failAt, Action? failing = null) : Stream
    {
        public const string Message = "test: the weight stream failed part-way";
        private void Check(long end) { if (inner.Position <= failAt && failAt < end) { failing?.Invoke(); throw new IOException(Message); } }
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
