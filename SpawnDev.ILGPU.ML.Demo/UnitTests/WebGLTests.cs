using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;
using SpawnDev.ILGPU.WebGL;
using SpawnDev.ILGPU.WebGL.Backend;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.UnitTests
{
    /// <summary>
    /// WebGL2 backend tests. Inherits all shared tests from BackendTestBase
    /// and overrides unsupported features (shared memory, barriers, broadcasts,
    /// subgroups — WebGL2 vertex shaders are single-threaded with no workgroups).
    /// </summary>
    public class WebGLTests : MLTestBase
    {
        private readonly System.Net.Http.HttpClient _http;

        public WebGLTests(System.Net.Http.HttpClient http)
        {
            _http = http;
        }

        private static bool _hadWebGL;
        protected override string BackendName => "WebGL";

        protected override System.Net.Http.HttpClient? GetHttpClient() => _http;

        protected override async Task<(Context context, Accelerator accelerator)> CreateAcceleratorAsync()
        {
            var builder = MLContext.Create();
            await builder.WebGL();
            var context = builder.ToContext();
            var devices = context.GetWebGLDevices();
            // Chrome stops giving a page WebGL contexts after a few GPU resets (12-16, an Apple GPU: 1,199 tests then read as "not supported" and the run
            // looked mostly fine). WebGL that was here and is gone is a failure, not a missing feature.
            if (devices.Count == 0 && _hadWebGL) throw new Exception("WebGL was available earlier in this page and is gone: an earlier test broke it");
            if (devices.Count == 0)
                throw new UnsupportedTestException("No WebGL2 devices found");
            _hadWebGL = true;
            var accelerator = devices[0].CreateAccelerator(context);
            return (context, accelerator);
        }

        //protected override async Task<(Context context, Accelerator accelerator)> CreateEmulatedAcceleratorAsync()
        //{
        //    var builder = MLContext.Create();
        //    await builder.WebGL();
        //    var context = builder.ToContext();
        //    var devices = context.GetWebGLDevices();
        //    if (devices.Count == 0)
        //        throw new UnsupportedTestException("No WebGL2 devices found");
        //    var accelerator = devices[0].CreateAccelerator(context, new WebGLBackendOptions
        //    {
        //        F64Emulation = F64EmulationMode.Dekker,
        //    });
        //    return (context, accelerator);
        //}

    }
}
