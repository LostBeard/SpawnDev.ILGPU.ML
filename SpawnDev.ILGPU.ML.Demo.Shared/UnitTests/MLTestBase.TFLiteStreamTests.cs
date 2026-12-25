using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.ILGPU.ML.TFLite;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A .tflite file loads from a stream without entering .NET memory (TJ, 12-16): the loader reads its tables only, then sends each weight to the GPU. Against the
    /// in-memory loader: the same graph, the same small constants, the same output bits; async reads only (what a browser's stream allows); and the parts held while
    /// parsing are a small piece of the file. BlazeFace (0.2 MB, float16 with DEQUANTIZE) and EfficientNet-Lite0 (18.6 MB, float32).
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> TFLite_StreamLoad_MatchesInMemory_AndReadsOnlyItsTables() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available for this backend");
        var notes = new List<string>();
        foreach (var file in new[] { "blaze-face", "efficientnet-lite0" })
        {
            byte[] bytes;
            try { bytes = await http.GetByteArrayAsync($"models/{file}/model.tflite"); }
            catch (HttpRequestException ex) { throw new UnsupportedTestException($"{file} is not served by this lane ({ex.Message})"); }

            var (graph, weights) = TFLiteLoader.LoadModel(bytes);
            var s = await TFLiteLoader.LoadFromStreamAsync(new AsyncReadsOnly(bytes), default);
            if (!s.Graph.Nodes.Select(Describe).SequenceEqual(graph.Nodes.Select(Describe))) throw new Exception($"{file}: the streamed graph differs");
            if (!s.Graph.Initializers.Keys.Order().SequenceEqual(graph.Initializers.Keys.Order())) throw new Exception($"{file}: the streamed initializers differ");
            foreach (var (name, data) in weights)
                if (s.Weights.TryGetValue(name, out var small) ? !small.AsSpan().SequenceEqual(data) : !s.Deferred.ContainsKey(name)) throw new Exception($"{file}: constant '{name}' differs or is missing");
            long held = s.Model.Sparse!.HeldBytes;
            if (bytes.Length > 10_000_000 && held > bytes.Length / 8) throw new Exception($"{file}: parsing held {held:N0} of {bytes.Length:N0} bytes");

            using var whole = InferenceSession.CreateFromTFLite(accelerator, bytes);
            using var streamed = await InferenceSession.CreateFromStreamAsync(accelerator, new AsyncReadsOnly(bytes));
            var want = await Run(accelerator, whole); var got = await Run(accelerator, streamed);
            for (int o = 0; o < want.Count; o++)
                if (!got[o].AsSpan().SequenceEqual(want[o])) throw new Exception($"{file}: output {o} of the streamed session differs");
            if (want.All(o => o.All(v => v == 0))) throw new Exception($"{file}: all outputs are zero");
            notes.Add($"{file}: {bytes.Length / 1048576.0:F1} MB, {held / 1024} KB held to parse, {s.Deferred.Count} weights streamed, {want.Count} outputs identical");
        }
        return string.Join("; ", notes);
    });

    /// <summary>
    /// In a browser the URL loader keeps a .tflite download in JavaScript too, to the end of the load. The first load of a page also pays for what .NET sets up once (11 MB on a machine that had run nothing before); the second one shows what a model costs.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> TFLite_FromUrl_Browser_KeepsTheModelOutOfTheManagedHeap() => await RunTest(async accelerator =>
    {
        RequireBrowserRuntime();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available for this backend");
        long size = 0, allocated = 0; var each = new List<string>();
        for (int load = 0; load < 2; load++)
        {
            long down0 = BrowserModelDownload.BytesDownloaded, alloc0 = GC.GetTotalAllocatedBytes();
            using var session = await InferenceSession.CreateFromTFLiteAsync(accelerator, http, "models/efficientnet-lite0/model.tflite");
            allocated = GC.GetTotalAllocatedBytes() - alloc0; size = BrowserModelDownload.BytesDownloaded - down0; each.Add($"{allocated / 1048576.0:F1}");
            if (size < 18_000_000) throw new Exception($"{size:N0} bytes went through the browser-side download; the model is 18.6 MB");
        }
        if (allocated > size / 2) throw new Exception($".NET allocated {allocated:N0} bytes while loading a {size:N0}-byte model again ({string.Join(", then ", each)} MB)");
        return $"{size / 1048576.0:F1} MB model, {string.Join(", then ", each)} MB allocated in .NET";
    });

    private static string Describe(Graph.GraphNode n) => $"{n.OpType}({string.Join(",", n.Inputs)})->{string.Join(",", n.Outputs)} {string.Join(";", (n.Attributes ?? new()).OrderBy(a => a.Key).Select(a => $"{a.Key}={a.Value}"))}";

    private static async Task<List<float[]>> Run(Accelerator accelerator, InferenceSession session)
    {
        var name = session.InputNames[0];
        var shape = session.InputShapes[name].Select(d => Math.Max(1, d)).ToArray();
        var rnd = new Random(9);
        using var x = accelerator.Allocate1D(Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(_ => (float)rnd.NextDouble() * 2 - 1).ToArray());
        var outputs = await session.RunAsync(new Dictionary<string, Tensor> { [name] = new Tensor(x.View, shape) });
        var result = new List<float[]>();
        foreach (var o in session.OutputNames) result.Add(await outputs[o].Data.SubView(0, outputs[o].ElementCount).CopyToHostAsync());
        return result;
    }

    private sealed class AsyncReadsOnly(byte[] data) : MemoryStream(data, writable: false)
    {
        private static Exception No() => new NotSupportedException("a synchronous read: a browser's stream has none");
        private bool _async;
        public override int Read(byte[] buffer, int offset, int count) => _async ? base.Read(buffer, offset, count) : throw No();
        public override int Read(Span<byte> buffer) => _async ? base.Read(buffer) : throw No();
        public override int ReadByte() => throw No();
        public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken ct = default)
        {
            await Task.Yield();
            _async = true;
            try { return base.Read(buffer.Span); } finally { _async = false; }
        }
        public override async Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken ct) => await ReadAsync(buffer.AsMemory(offset, count), ct);
    }
}
