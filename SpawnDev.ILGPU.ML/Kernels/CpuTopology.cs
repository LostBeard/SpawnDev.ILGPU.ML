using System.Runtime.InteropServices;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The machine's PHYSICAL core count, asked of the OS (2026-12-26, Joshua Bredwell + Kira Bredwell). .NET only reports logical
/// processors (<see cref="Environment.ProcessorCount"/>), so the CPU backends' worker pool used to guess physical = logical / 2:
/// right with hyperthreading, half the cores without it (a 4-core / 4-thread CPU got 2 workers). Windows:
/// GetLogicalProcessorInformationEx(RelationProcessorCore), one record per core. Linux: distinct (physical_package_id, core_id)
/// pairs under /sys/devices/system/cpu, else /proc/cpuinfo. macOS: sysctl hw.physicalcpu. Anything else, or any failure: the old
/// logical / 2 guess. Never more than <see cref="Environment.ProcessorCount"/> (which already honours affinity and container limits).
/// </summary>
public static class CpuTopology
{
    private static readonly Lazy<(int Cores, string Source)> _cores = new(Detect);

    /// <summary>Physical cores this process can use (at least 1).</summary>
    public static int PhysicalCores => _cores.Value.Cores;

    /// <summary>Where <see cref="PhysicalCores"/> came from ("windows", "linux-sysfs", "linux-cpuinfo", "macos", "guess").</summary>
    public static string Source => _cores.Value.Source;

    private static (int, string) Detect()
    {
        int logical = Math.Max(1, Environment.ProcessorCount);
        int n = 0; string src = "guess";
        try
        {
            if (OperatingSystem.IsWindows()) { n = WindowsCores(); src = "windows"; }
            else if (OperatingSystem.IsLinux()) { n = LinuxSysfsCores(); src = "linux-sysfs"; if (n <= 0) { n = LinuxCpuInfoCores(); src = "linux-cpuinfo"; } }
            else if (OperatingSystem.IsMacOS()) { n = MacCores(); src = "macos"; }
        }
        catch { n = 0; }
        if (n <= 0) { n = Math.Max(1, logical / 2); src = "guess"; }
        return (Math.Clamp(n, 1, logical), src);
    }

    // ── Windows ──
    private const int RelationProcessorCore = 0;

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetLogicalProcessorInformationEx(int relationshipType, IntPtr buffer, ref uint returnedLength);

    private static int WindowsCores()
    {
        uint len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, IntPtr.Zero, ref len);   // asks for the size
        if (len == 0) return 0;
        IntPtr buf = Marshal.AllocHGlobal((int)len);
        try
        {
            if (!GetLogicalProcessorInformationEx(RelationProcessorCore, buf, ref len)) return 0;
            // SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX records: { int Relationship; int Size; ... }, each Size bytes long
            int count = 0;
            for (uint off = 0; off + 8 <= len;)
            {
                int size = Marshal.ReadInt32(buf, (int)off + 4);
                if (size <= 0) break;
                if (Marshal.ReadInt32(buf, (int)off) == RelationProcessorCore) count++;
                off += (uint)size;
            }
            return count;
        }
        finally { Marshal.FreeHGlobal(buf); }
    }

    // ── Linux ──
    private static int LinuxSysfsCores()
    {
        const string root = "/sys/devices/system/cpu";
        if (!Directory.Exists(root)) return 0;
        var cores = new HashSet<(string, string)>();
        foreach (var dir in Directory.EnumerateDirectories(root, "cpu*"))
        {
            string name = Path.GetFileName(dir);
            if (name.Length <= 3 || !name.AsSpan(3).ToString().All(char.IsDigit)) continue;   // cpu0, cpu1, ... (not cpufreq, cpuidle)
            string topo = Path.Combine(dir, "topology");
            string pkg = Path.Combine(topo, "physical_package_id"), core = Path.Combine(topo, "core_id");
            if (!File.Exists(pkg) || !File.Exists(core)) continue;   // offline CPUs have no topology
            cores.Add((File.ReadAllText(pkg).Trim(), File.ReadAllText(core).Trim()));
        }
        return cores.Count;
    }

    private static int LinuxCpuInfoCores()
    {
        if (!File.Exists("/proc/cpuinfo")) return 0;
        var cores = new HashSet<(string, string)>();
        string phys = "0", core = "";
        foreach (var line in File.ReadLines("/proc/cpuinfo"))
        {
            int colon = line.IndexOf(':');
            if (line.Trim().Length == 0) { if (core.Length > 0) cores.Add((phys, core)); phys = "0"; core = ""; continue; }
            if (colon < 0) continue;
            string key = line[..colon].Trim(), val = line[(colon + 1)..].Trim();
            if (key == "physical id") phys = val;
            else if (key == "core id") core = val;
        }
        if (core.Length > 0) cores.Add((phys, core));
        return cores.Count;
    }

    // ── macOS ──
    [DllImport("libc", EntryPoint = "sysctlbyname")]
    private static extern int SysCtlByName(string name, out int value, ref IntPtr size, IntPtr newValue, IntPtr newSize);

    private static int MacCores()
    {
        IntPtr size = (IntPtr)sizeof(int);
        return SysCtlByName("hw.physicalcpu", out int v, ref size, IntPtr.Zero, IntPtr.Zero) == 0 ? v : 0;
    }
}
