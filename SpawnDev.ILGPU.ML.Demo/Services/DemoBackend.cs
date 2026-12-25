using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Demo.Components;

namespace SpawnDev.ILGPU.ML.Demo.Services;

/// <summary>
/// A demo page's backend: which one runs, why, and what to tell the visitor (DemoLayout shows <see cref="Notice"/> and <see cref="Error"/>).
/// A page starts on the best backend that really creates a device: WebGPU, then WebGL, then Wasm, of those the page offers (Wasm before a WebGL the browser
/// only emulates on the CPU). A backend the visitor PICKED is
/// used or reported as unavailable, never swapped for another. 2026-12-16 (TJ, a Windows 11 machine without WebGPU): ten pages stopped at "No WebGPU device
/// available" (four of them only in the console), and on most pages the dropdown changed the label while the model kept running where it was.
/// </summary>
public sealed class DemoBackend
{
    private static readonly string[] BestFirst = { "WebGPU", "WebGL", "Wasm" };
    private bool _picked;

    /// <summary>Shown as information: the page runs on another backend than its default, and why.</summary>
    public string? Notice { get; private set; }

    /// <summary>Shown as an error. Pages also put a failed model load here (<see cref="Fail"/>).</summary>
    public string? Error { get; private set; }

    /// <summary>The visitor chose a backend in the dropdown: from now on that one, or an error.</summary>
    public void Pick() { _picked = true; Notice = null; Error = null; }

    /// <summary>A new run starts: the last run's error goes.</summary>
    public void ClearError() => Error = null;

    /// <summary>Reports a failure on the page and in the console (with the stack).</summary>
    public void Fail(string what, Exception ex)
    {
        Error = $"{what}: {ex.Message}";
        Console.WriteLine($"[Demo] {what}: {ex}");
    }

    /// <summary>
    /// Creates the accelerator and returns it with the backend it runs on: assign both. Null when no backend works (<see cref="Error"/> then says why for each).
    /// </summary>
    public async Task<(Accelerator? Accelerator, string Backend)> CreateAsync(Context context, string wanted, IEnumerable<BackendSelector.BackendInfo> offered)
    {
        Notice = null; Error = null;
        var ids = offered.Select(b => b.Id).ToHashSet();
        var tries = _picked ? new[] { wanted } : BestFirst.Where(ids.Contains).OrderBy(id => id == wanted ? 0 : 1).ToArray();
        var reasons = new List<string>();
        if (!_picked && tries.Contains("WebGL") && tries.Contains("Wasm") && SoftwareWebGL(context) is string renderer)
        {
            tries = tries.Where(id => id != "WebGL").Append("WebGL").ToArray();
            reasons.Add($"WebGL is emulated here: {renderer}");
        }
        foreach (var id in tries)
        {
            try
            {
                var accelerator = id switch
                {
                    "WebGPU" => await CreateAsync<SpawnDev.ILGPU.WebGPU.WebGPUILGPUDevice>(context),
                    "WebGL" => await CreateAsync<SpawnDev.ILGPU.WebGL.WebGLILGPUDevice>(context),
                    "Wasm" => await CreateAsync<SpawnDev.ILGPU.Wasm.WasmILGPUDevice>(context),
                    _ => null,
                };
                if (accelerator != null)
                {
                    if (id != wanted) Notice = $"{wanted} isn't available in this browser, so this demo is running on {id}. It may be slower.";
                    Console.WriteLine($"[Demo] running on {id}{(reasons.Count > 0 ? $" ({string.Join("; ", reasons)})" : "")}");
                    return (accelerator, id);
                }
                reasons.Add($"{id}: no device");
            }
            catch (Exception ex)
            {
                reasons.Add($"{id}: {ex.Message}");
                Console.WriteLine($"[Demo] {id} could not be created: {ex}");
            }
        }
        Error = _picked
            ? $"{wanted} isn't available in this browser ({string.Join("; ", reasons)}). Pick another backend."
            : $"None of this demo's backends work in this browser ({string.Join("; ", reasons)}).";
        return (null, wanted);
    }

    /// <summary>
    /// The renderer's name when the browser runs WebGL on the CPU (a machine without a usable GPU), else null. MEASURED 2026-12-16, the live demo on such a
    /// Windows 11 machine (Chrome, SwiftShader): Style Transfer 60 s on WebGL, 8 s on Wasm; Super Resolution 135 / 25; Pose 6.6 / 1.6; Detect 44 / 8.5.
    /// </summary>
    private static string? SoftwareWebGL(Context context)
    {
        try
        {
            var devices = context.GetDevices<SpawnDev.ILGPU.WebGL.WebGLILGPUDevice>();
            var name = devices.Count > 0 ? devices[0].Name : null;
            return name != null && SoftwareRenderers.Any(s => name.Contains(s, StringComparison.OrdinalIgnoreCase)) ? name : null;
        }
        catch { return null; }   // no WebGL at all: the loop says so
    }
    private static readonly string[] SoftwareRenderers = { "SwiftShader", "Basic Render", "llvmpipe", "softpipe", "Software" };

    private static async Task<Accelerator?> CreateAsync<TDevice>(Context context) where TDevice : Device
    {
        var devices = context.GetDevices<TDevice>();
        return devices.Count > 0 ? Watch(await devices[0].CreateAcceleratorAsync(context)) : null;
    }

    private static readonly List<WeakReference<SpawnDev.ILGPU.WebGPU.WebGPUAccelerator>> _watched = new();

    /// <summary>Counts this device's programs in <see cref="BuildingGpuPrograms"/>: for a page that creates its device itself. Backends other than WebGPU have none to wait for.</summary>
    public static Accelerator? Watch(Accelerator? accelerator)
    {
        if (accelerator is SpawnDev.ILGPU.WebGPU.WebGPUAccelerator web) _watched.Add(new(web));
        return accelerator;
    }

    /// <summary>How many GPU programs the browser is still building for the pages' devices.</summary>
    public static int BuildingGpuPrograms
    {
        get
        {
            _watched.RemoveAll(w => !w.TryGetTarget(out var gone) || gone.IsDisposed);
            return _watched.Sum(w => w.TryGetTarget(out var web) ? web.BuildingPipelineCount : 0);
        }
    }
}
