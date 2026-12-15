using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.UnitTests;

/// <summary>
/// Runs ML kernel tests on the WebGPU backend.
/// WebGPU uses the TILED MatMul (shared memory + barriers).
/// If tests pass on CPU but fail here, the tiled MatMul WGSL codegen is the bug.
///
/// Test methods are declared here directly because UnitTestsView discovers
/// via DeclaredOnly reflection — inherited methods from the abstract base aren't found.
/// Each method delegates to the shared implementation in MLTestBase.
/// </summary>
public class WebGPUTests : MLTestBase
{
    private readonly System.Net.Http.HttpClient _http;
    private readonly SpawnDev.WebTorrent.WebTorrentClient _webTorrent;
    private readonly SpawnDev.AsyncFileSystem.IAsyncFS _asyncFs;

    public WebGPUTests(System.Net.Http.HttpClient http, SpawnDev.WebTorrent.WebTorrentClient webTorrent, SpawnDev.AsyncFileSystem.IAsyncFS asyncFs)
    {
        _http = http;
        _webTorrent = webTorrent;
        _asyncFs = asyncFs;
    }

    protected override string BackendName => "WebGPU";

    protected override System.Net.Http.HttpClient? GetHttpClient() => _http;

    // The DEMO's OPFS-backed client + filesystem (Program.cs) — so a download measurement exercises the real demo path.
    protected override SpawnDev.WebTorrent.WebTorrentClient? GetWebTorrentClient() => _webTorrent;
    protected override SpawnDev.AsyncFileSystem.IAsyncFS? GetAsyncFS() => _asyncFs;

    protected override async Task<(Context context, Accelerator accelerator)> CreateAcceleratorAsync()
    {
        var builder = MLContext.Create();
        await builder.WebGPU();
        var context = builder.ToContext();
        var devices = context.GetWebGPUDevices();
        if (devices.Count == 0)
            throw new UnsupportedTestException("No WebGPU devices found");
        var accelerator = await devices[0].CreateAcceleratorAsync(context);
        return (context, accelerator);
    }

    /// <summary>
    /// DIAGNOSTIC/REGRESSION: the WebGPU device must be created with the ADAPTER'S maxStorageBufferBindingSize,
    /// not the 128 MiB spec default. Models with a &gt;128 MiB storage binding (DA3 depth, the transformer
    /// Gather in TextGen - and SpawnDev.AI's chat model) fail at dispatch with
    /// "Binding size (N) is larger than the maximum storage buffer binding size (134217728)" when the device
    /// falls back to the default. WebGPUNativeAccelerator.CreateAsync requests requiredLimits from the adapter;
    /// this proves the request actually took effect on the live device. No model download - just device probe.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task WebGPU_DeviceStorageBufferLimit_MatchesAdapter() => await RunTest(async accelerator =>
    {
        var prevVerbose = WebGPUBackend.VerboseLogging;
        WebGPUBackend.VerboseLogging = true;
        try
        {
            var acc = ((WebGPUAccelerator)accelerator).NativeAccelerator;

            long? adapterMax = null;
            try { using var al = acc.Device?.Adapter?.Limits; adapterMax = al?.MaxStorageBufferBindingSize; } catch { }

            long? deviceMax = null;
            try { using var dl = acc.NativeDevice?.Limits; deviceMax = dl?.MaxStorageBufferBindingSize; } catch { }

            Console.WriteLine($"[LIMITPROBE] adapter.maxStorageBufferBindingSize={adapterMax}  device.maxStorageBufferBindingSize={deviceMax}  (spec default=134217728)");

            if (deviceMax is null)
                throw new Exception("could not read device.limits.maxStorageBufferBindingSize");

            // The device must have been granted the adapter's higher limit. The bug (2026-08-16 GH-Pages run):
            // device stuck at the 134217728 default while the adapter advertised ~2 GiB.
            if (adapterMax is > 134217728 && deviceMax <= 134217728)
                throw new Exception(
                    $"DEVICE DID NOT GET ADAPTER LIMIT: adapter allows {adapterMax} but device was created with only " +
                    $"{deviceMax} - a >128 MiB storage binding will fail at dispatch. requiredLimits was not applied.");

            Console.WriteLine($"[LIMITPROBE] PASS - device granted {deviceMax} storage-buffer binding");
        }
        finally { WebGPUBackend.VerboseLogging = prevVerbose; }
    });


    /// <summary>
    /// The Mac path on any PC (12-14, Data: on Apple Metal ILGPU's probe finds native f16 unrounded, so Half runs EMULATED; TJ's BrowserStack Mac run of
    /// the deployed demo gave a "totally bad" DAv3 depth map): DA3-Small (the demo's onnx-community model, 224 gradient input as DA3Small_DepthMap_NotFlat)
    /// on an accelerator created with <see cref="WebGPUBackend.ForceEmulatedF16"/> must match the same model on the normal accelerator (relative max error
    /// 1e-3 of the output range). A WGSL compile failure on the emulated path (Data's "cannot assign to 'let'") fails the run outright.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "HeavyModel")]
    public async Task<string> DA3Small_EmulatedF16_MatchesNativeF16() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var onnxBytes = await InferenceSession.DownloadBytesChunkedAsync(http, HuggingFaceClient.GetDownloadUrl("onnx-community/depth-anything-v3-small", "onnx/model.onnx"));
        var extDataBytes = await InferenceSession.DownloadBytesChunkedAsync(http, HuggingFaceClient.GetDownloadUrl("onnx-community/depth-anything-v3-small", "onnx/model.onnx_data"));
        var inputData = new float[3 * 224 * 224];
        for (int c = 0; c < 3; c++) for (int y = 0; y < 224; y++) for (int x = 0; x < 224; x++) inputData[c * 224 * 224 + y * 224 + x] = (x / 223f) * 2f - 1f + 0.3f * MathF.Sin(y * 0.07f);
        async Task<float[]> Depth(Accelerator acc)
        {
            using var session = InferenceSession.CreateFromOnnx(acc, onnxBytes, inputShapes: new Dictionary<string, int[]> { ["pixel_values"] = new[] { 1, 1, 3, 224, 224 } }, externalData: extDataBytes);
            using var inputBuf = acc.Allocate1D(inputData);
            var outputs = await session.RunAsync(new Dictionary<string, Tensor> { [session.InputNames[0]] = new Tensor(inputBuf.View, new[] { 1, 1, 3, 224, 224 }) });
            var output = outputs[session.OutputNames[0]];
            int elems = output.ElementCount;
            using var readBuf = acc.Allocate1D<float>(elems);
            new ElementWiseKernels(acc).Scale(output.Data.SubView(0, elems), readBuf.View, elems, 1f);
            await acc.SynchronizeAsync();
            return await readBuf.CopyToHostAsync<float>(0, elems);
        }
        var native = await Depth(accelerator);
        float[] emulated;
        bool saved = WebGPUBackend.ForceEmulatedF16;
        WebGPUBackend.ForceEmulatedF16 = true;
        try
        {
            var (ctx2, acc2) = await CreateAcceleratorAsync();
            using (ctx2) using (acc2) { emulated = await Depth(acc2); }
        }
        finally { WebGPUBackend.ForceEmulatedF16 = saved; }
        float min = float.MaxValue, max = float.MinValue; double worst = 0; int nan = 0;
        for (int i = 0; i < native.Length; i++) { min = MathF.Min(min, native[i]); max = MathF.Max(max, native[i]); }
        for (int i = 0; i < native.Length; i++)
        {
            if (!float.IsFinite(emulated[i])) { nan++; continue; }
            worst = Math.Max(worst, Math.Abs(emulated[i] - native[i]));
        }
        double rel = worst / Math.Max(1e-6, max - min);
        string line = $"DA3-Small 224: emulated-f16 vs the normal accelerator: max |diff| {worst:E2} = {rel:E2} of the range [{min:F3}, {max:F3}], {nan} non-finite";
        Console.WriteLine("[DA3F16] " + line);
        if (nan > 0 || rel > 1e-3) throw new Exception(line);
        return line;
    });
}
