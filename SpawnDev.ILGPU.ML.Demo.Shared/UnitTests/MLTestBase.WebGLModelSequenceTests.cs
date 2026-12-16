using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.WebGL;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Two models one after the other on ONE WebGL accelerator, as the demo's benchmark page runs them (12-16, TJ and Lore, Apple GPUs): SqueezeNet, its
    /// session disposed, then Style Transfer. On ANGLE over Metal the second model's first shader compiles failed ("compile error with no log") although each
    /// model alone works, so every test that gets its own accelerator missed it. Runs with ILGPU's WebGL canary (a known-answer draw after every worker
    /// operation), which names the first operation that leaves the context broken.
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task<string> WebGL_ClassificationThenStyle_OnOneAccelerator() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGL) throw new UnsupportedTestException("a WebGL sequence");
        var js = RequireBrowserRuntime();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available for this backend");
        bool canaryWas = WebGLAccelerator.DebugDispatchCanary;
        WebGLAccelerator.DebugDispatchCanary = true;   // read when an accelerator is created: the sequence runs on its own
        try
        {
            var builder = MLContext.Create();
            await builder.AllAcceleratorsAsync();
            using var context = builder.ToContext();
            using var gl = await context.GetDevices<WebGLILGPUDevice>()[0].CreateAcceleratorAsync(context);
            static int[] Gradient(int w, int h)
            {
                var p = new int[w * h];
                for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) p[y * w + x] = (int)(x * 255f / w) | ((int)(y * 255f / h) << 8) | (128 << 16) | (0xFF << 24);
                return p;
            }
            string label;
            using (var hub = new ModelHub(js))
            {
                var session = await InferenceSession.CreateFromHuggingFaceAsync(gl, hub, ModelHub.KnownModels.SqueezeNet, "squeezenet1.1-7.onnx", http: http);
                var pipeline = new ClassificationPipeline(session, gl);
                var top = await pipeline.ClassifyAsync(Gradient(224, 224), 224, 224, 1);
                label = top.First().ToString() ?? "";
                Console.WriteLine($"[WebGLSequence] classification done: {label}");
                pipeline.Dispose();
                session.Dispose();
            }
            using (var hub = new ModelHub(js))
            {
                var session = await InferenceSession.CreateFromHuggingFaceAsync(gl, hub, ModelHub.KnownModels.StyleMosaic, "mosaic-9.onnx", http: http);
                Console.WriteLine("[WebGLSequence] style loaded");
                var pipeline = new StyleTransferPipeline(session, gl);
                var styled = await pipeline.TransferAsync(Gradient(64, 64), 64, 64);
                int distinct = styled.RgbaPixels.Distinct().Count();
                if (distinct < 100) throw new Exception($"the styled picture has {distinct} distinct colours: not a picture");
                pipeline.Dispose();
                session.Dispose();
                Console.WriteLine($"[WebGLSequence] style done: {styled.Width}x{styled.Height}, {distinct} colours");
                return $"{label}; then style {styled.Width}x{styled.Height}, {distinct} colours, canary clean";
            }
        }
        finally { WebGLAccelerator.DebugDispatchCanary = canaryWas; }
    });
}
