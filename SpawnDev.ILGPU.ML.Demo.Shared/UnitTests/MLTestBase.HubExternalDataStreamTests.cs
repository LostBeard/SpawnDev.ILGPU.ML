using ILGPU;
using ILGPU.Runtime;
using SpawnDev.SpawnJS;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Audit V2 (2026-11-30): <see cref="InferenceSession.CreateFromHuggingFaceAsync"/> on an EXTERNAL-DATA ONNX model (DAv3-small: onnx/model.onnx +
    /// onnx/model.onnx_data) streams both files from the OPFS cache. It used to take ModelHub.LoadAsync's byte[] path for both (the whole weights file
    /// on the WASM heap). Oracle: the in-memory load (CreateFromOnnx with externalData bytes) on the same input, outputs bit-identical; and the hub
    /// load's managed allocation must stay well under the weights file. Browser (OPFS) only; HeavyModel (~100 MB download, cached after the first run).
    /// </summary>
    [TestMethod(Timeout = 900000, Category = "HeavyModel")]
    public async Task HuggingFaceExternalData_StreamsBothFiles_MatchesInMemoryLoad() => await RunTest(async accelerator =>
    {
        var js = SpawnJSRuntime.Instance;
        if (js == null || !js.IsBrowser) throw new UnsupportedTestException("ModelHub caches in OPFS - browser only");
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("one browser lane is enough (WebGPU)");
        const string repo = "onnx-community/depth-anything-v3-small";
        var shapes = new Dictionary<string, int[]> { ["pixel_values"] = new[] { 1, 1, 3, 224, 224 } };
        var rng = new Random(42);
        var input = new float[3 * 224 * 224];
        for (int i = 0; i < input.Length; i++) input[i] = (float)(rng.NextDouble() * 2 - 1);
        using var inputBuf = accelerator.Allocate1D(input);

        async Task<float[]> RunFirstOutput(InferenceSession s)
        {
            var outputs = await s.RunAsync(new Dictionary<string, Tensor> { [s.InputNames[0]] = new Tensor(inputBuf.View, new[] { 1, 1, 3, 224, 224 }) });
            var t = outputs[s.OutputNames[0]];
            using var copy = accelerator.Allocate1D<float>(t.ElementCount);
            copy.View.CopyFrom(t.Data.SubView(0, t.ElementCount));
            return await copy.CopyToHostAsync<float>(0, t.ElementCount);
        }

        // the hub (streamed) load first, with the managed allocation of the create alone
        float[] streamed; long hubAlloc, dataBytes;
        using (var hub = new ModelHub(js))
        {
            // warm the OPFS cache so the measured create is a load, not a download
            await (await hub.OpenStreamAsync(repo, "onnx/model.onnx"))!.DisposeAsync();
            var data = await hub.OpenStreamAsync(repo, "onnx/model.onnx_data");
            dataBytes = data!.Length; await data.DisposeAsync();
            GC.Collect(); GC.WaitForPendingFinalizers(); GC.Collect();
            long a0 = GC.GetTotalAllocatedBytes(true);
            using var s = await InferenceSession.CreateFromHuggingFaceAsync(accelerator, hub, repo, "onnx/model.onnx", inputShapes: shapes);
            hubAlloc = GC.GetTotalAllocatedBytes(true) - a0;
            streamed = await RunFirstOutput(s);
        }

        // oracle: the in-memory external-data load (bytes on the heap on purpose; this is the reference, not the path under test)
        var http = GetHttpClient();
        var onnx = await InferenceSession.DownloadBytesChunkedAsync(http, HuggingFaceClient.GetDownloadUrl(repo, "onnx/model.onnx"));
        var ext = await InferenceSession.DownloadBytesChunkedAsync(http, HuggingFaceClient.GetDownloadUrl(repo, "onnx/model.onnx_data"));
        float[] reference;
        using (var s = InferenceSession.CreateFromOnnx(accelerator, onnx, inputShapes: shapes, externalData: ext))
            reference = await RunFirstOutput(s);

        int diff = 0;
        for (int i = 0; i < reference.Length; i++) if (BitConverter.SingleToInt32Bits(reference[i]) != BitConverter.SingleToInt32Bits(streamed[i])) diff++;
        var report = $"weights file {dataBytes / 1e6:F1} MB; hub load allocated {hubAlloc / 1e6:F1} MB managed; output {diff} of {reference.Length} values differ from the in-memory load";
        Console.WriteLine("[HubExtData] " + report);
        if (streamed.Length != reference.Length || diff != 0) throw new Exception(report);
        if (hubAlloc > dataBytes / 4) throw new Exception("the hub load put the weights on the managed heap: " + report);
        return report;
    });
}
