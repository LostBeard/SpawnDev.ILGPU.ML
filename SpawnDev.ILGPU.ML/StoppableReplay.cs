using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.ILGPU.ML;

/// <summary>
/// A recorded WebGPU step that stops on the device and goes on where it stopped. Behind its first router every program checks a flag before anything else, so a step whose experts are not all on the device changes nothing after the
/// router that found one missing; the host brings it and replays from there. tools/browser-probes/stoppable_plan.js, loaded beside SpawnDev.ILGPU's own replay helper until 5.4.97 has it.
/// </summary>
internal sealed class StoppableReplay : IDisposable
{
    private const string Js = "ilgpuStoppablePlan";
    private static Task? _load;
    private readonly WebGPUDispatchPlan _plan; private int _id;

    private StoppableReplay(WebGPUDispatchPlan plan, int id) { _plan = plan; _id = id; }

    /// <summary>Before the kernels of a model are built that is to be recorded this way: the WGSL of each has to be known later.</summary>
    public static async Task PrepareAsync(WebGPUAccelerator accelerator)
    {
        await (_load ??= LoadAsync()).ConfigureAwait(false);
        SpawnJSRuntime.Instance.CallVoid($"{Js}.keepSources", Device(accelerator));
    }

    private static async Task LoadAsync()
    {
        await WebGPUDispatchPlan.LoadHelperAsync().ConfigureAwait(false);
        using var s = typeof(StoppableReplay).Assembly.GetManifestResourceStream("stoppable_plan.js") ?? throw new InvalidOperationException("stoppable_plan.js is not embedded"); using var ms = new MemoryStream(); s.CopyTo(ms);
        using var module = await SpawnJSRuntime.Instance.Import("data:text/javascript;base64," + Convert.ToBase64String(ms.GetBuffer(), 0, (int)ms.Length)).ConfigureAwait(false);
        SpawnJSRuntime.Instance.CallVoid($"{Js}.install");
    }

    private static GPUDevice Device(WebGPUAccelerator accelerator) => accelerator.NativeAccelerator.NativeDevice ?? throw new InvalidOperationException("the WebGPU device is gone");

    /// <summary>The stoppable twin of a recorded step. <paramref name="step"/>: its first word is 0xFFFFFFFF as long as nothing is missing; <paramref name="routers"/>: the entries of the dispatches that may write another number there.</summary>
    public static async Task<StoppableReplay> MakeAsync(WebGPUAccelerator accelerator, WebGPUDispatchPlan plan, GPUBuffer step, long stepOffset, int[] routers)
    {
        var js = SpawnJSRuntime.Instance; js.CallVoid($"{Js}.next", -1); await plan.ReplayAsync().ConfigureAwait(false);     // runs nothing: the script takes the plan
        return new StoppableReplay(plan, await js.CallAsync<GPUDevice, GPUBuffer, double, int[], int>($"{Js}.makeOfTaken", Device(accelerator), step, (double)stepOffset, routers).ConfigureAwait(false));
    }

    /// <summary>Launches the step from <paramref name="entry"/> on: 0, or the router it stopped at.</summary>
    public async Task ReplayFromAsync(int entry) { SpawnJSRuntime.Instance.CallVoid($"{Js}.next", entry); await _plan.ReplayAsync().ConfigureAwait(false); }

    public void Dispose() { if (_id == 0) return; SpawnJSRuntime.Instance.CallVoid($"{Js}.release", _id); _id = 0; }
}
