using System.Globalization;
using System.Runtime.InteropServices;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// How much host memory is free, on the desktop. The system is asked itself: what .NET says (<see cref="GCMemoryInfo.MemoryLoadBytes"/>) is from one of its last collections and was several GB behind after a large model was closed
/// (measured by Lore, 2026-12-28). Cached files count as free. A limit on the process (container, job, GC settings) is respected.
/// </summary>
internal static class HostRoom
{
    /// <summary>What the process may still take, and all it may use.</summary>
    internal static (long Free, long All) Free()
    {
        var system = OperatingSystem.IsWindows() ? Windows() : OperatingSystem.IsLinux() ? Linux() : null; var i = GC.GetGCMemoryInfo(GCKind.Any);
        if (i.TotalAvailableMemoryBytes == 0 || system == null) { GC.Collect(0); i = GC.GetGCMemoryInfo(GCKind.Any); }      // before the first collection .NET knows nothing
        long all = i.TotalAvailableMemoryBytes;
        if (system is not var (free, total)) return (Math.Max(0, all - i.MemoryLoadBytes), all);                              // another system: .NET's figure is all there is
        // under a limit: what the process itself takes counts against it
        return (Math.Min(free, all >= total - total / 50 ? all : Math.Max(0, all - Environment.WorkingSet)), all);
    }

    /// <summary>
    /// The same after a full collection: a model that was closed leaves its arrays (20 GB of experts) to the next one, which may be far away. The system takes a moment to have them back, so this looks again until
    /// <paramref name="need"/> bytes are free, for at most two seconds.
    /// </summary>
    internal static long FreeAfterCollection(long need)
    {
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Aggressive, blocking: true, compacting: true);
        var clock = System.Diagnostics.Stopwatch.StartNew(); long free;
        while ((free = Free().Free) < need && clock.ElapsedMilliseconds < 2000) Thread.Sleep(100);
        return free;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryStatus { public uint Length, Load; public ulong TotalPhysical, FreePhysical, TotalPageFile, FreePageFile, TotalVirtual, FreeVirtual, FreeExtendedVirtual; }

    [DllImport("kernel32.dll", ExactSpelling = true)]
    private static extern int GlobalMemoryStatusEx(ref MemoryStatus status);

    private static (long Free, long Total)? Windows()
    {
        var s = new MemoryStatus { Length = (uint)Marshal.SizeOf<MemoryStatus>() };
        return GlobalMemoryStatusEx(ref s) != 0 ? ((long)s.FreePhysical, (long)s.TotalPhysical) : null;
    }

    private static (long Free, long Total)? Linux()
    {
        try { return Meminfo(File.ReadLines("/proc/meminfo")); }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException) { return null; }
    }

    /// <summary>MemAvailable and MemTotal of /proc/meminfo, whose lines are "MemAvailable:   12345 kB"; null when one is missing.</summary>
    internal static (long Free, long Total)? Meminfo(IEnumerable<string> lines)
    {
        long free = -1, total = -1;
        foreach (var line in lines)
        {
            if (line.StartsWith("MemTotal:", StringComparison.Ordinal)) total = Bytes(line); else if (line.StartsWith("MemAvailable:", StringComparison.Ordinal)) free = Bytes(line);
            if (free >= 0 && total >= 0) return (free, total);
        }
        return null;
        static long Bytes(string line) => line.Split(' ', StringSplitOptions.RemoveEmptyEntries) is { Length: >= 2 } w && long.TryParse(w[1], NumberStyles.None, CultureInfo.InvariantCulture, out long kb) ? kb * 1024 : -1;
    }
}
