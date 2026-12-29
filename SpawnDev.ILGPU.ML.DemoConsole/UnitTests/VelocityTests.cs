using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.DemoConsole.UnitTests;

/// <summary>
/// Runs ML kernel tests on the Velocity backend: the SIMD CPU accelerator that <see cref="MLContext.CreateContext"/> registers as the CPU
/// backend on 64-bit desktop processes (the plain interpreting CPU accelerator is <see cref="CPUTests"/>).
/// </summary>
public class VelocityTests : MLTestBase
{
    protected override string BackendName => "Velocity";

    protected override Task<(Context context, Accelerator accelerator)> CreateAcceleratorAsync()
    {
        var context = MLContext.CreateContext();
        var device = context.Devices.FirstOrDefault(d => d.AcceleratorType == AcceleratorType.Velocity)
            ?? throw new UnsupportedTestException("No Velocity device (32-bit process?)");
        var accelerator = device.CreateAccelerator(context);
        // VEL_TRIALS=0: no launches as .NET code to find out which way is faster; VEL_HOST=0: none at all, small ones neither
        if (accelerator is global::ILGPU.Runtime.Velocity.VelocityAccelerator v)
        {
            if (Environment.GetEnvironmentVariable("VEL_TRIALS") == "0") v.AdaptiveHostLaunches = false;
            if (Environment.GetEnvironmentVariable("VEL_HOST") == "0") { v.AdaptiveHostLaunches = false; v.HostLaunchMaxThreads = 0; }
        }
        return Task.FromResult((context, accelerator));
    }
}
