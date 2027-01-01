using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Graph;

/// <summary>For measurements: where the device is after each node, without waiting for it. A marker is put into the queue behind each node's launches (and at a few places inside a mixture of experts); the time between two markers is the
/// device's. Needs a context with profiling. DemoConsole GGUFSPEED "card" prints them.</summary>
internal static class CardMarks
{
    /// <summary>Null: off. What was passed, when the host was there, and the marker.</summary>
    internal static List<(string Name, long Host, ProfilingMarker At)>? List { get; set; }
    internal static void Here(Accelerator accelerator, string name)
    {
        if (List is not { } list) return;
        list.Add((Product is { } p ? $"{name}|{p.What} {(p.By.LastRowsKernel != "" ? p.By.LastRowsKernel : p.By.LastGemmKernel is { Length: > 0 } large ? large : "an older kernel")}" : name, System.Diagnostics.Stopwatch.GetTimestamp(), accelerator.DefaultStream.AddProfilingMarker()));
        Product = null;
    }
    /// <summary>The last product with a quantized weight since the last marker: its type and size, and who chose its kernel.</summary>
    internal static (string What, Kernels.FusedDequantMatMul By)? Product { get; set; }
}
