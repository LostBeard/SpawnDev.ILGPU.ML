using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace SpawnDev.ILGPU.ML.GGUF;

/// <summary>
/// Thousands of small rows out of a big local file (Qwen4's n-gram table: 16 rows of 72 bytes a token, out of 11.5 GB). On Windows a read costs 7 us even when its page is in the file cache, and a
/// mapped page costs next to nothing; PrefetchVirtualMemory asks the disk for all pages that are missing in one call, where touching them one by one would be a disk access each. 96,000 rows on NV1080
/// (4 cores, SATA SSD): 31 ms from the file cache instead of 700, and 0.9 s from the disk instead of 1.05 (128 reads in flight).
/// The mapping lives for one call: nothing keeps the file open afterwards, and the pages stay in the system's file cache, not in this process.
/// Only for files on a fixed local drive: a page that cannot be read (a network drive that is gone) is not an exception but the end of the process.
/// </summary>
internal static unsafe class MappedRows
{
    /// <summary>Fewer rows than this are read one by one: a mapping has its price too.</summary>
    public const int Least = 256;

    /// <summary>A/B: false = every row is a read of its own (env GGUF_MAPPED_ROWS=0).</summary>
    internal static bool Enabled = Environment.GetEnvironmentVariable("GGUF_MAPPED_ROWS") != "0";

    /// <summary>Calls of <see cref="Read"/> and <see cref="Prefetch"/> so far (tests).</summary>
    internal static int Reads, Prefetches;

    public static bool Serves(FileStream? file)
    {
        if (!Enabled || file == null || !OperatingSystem.IsWindowsVersionAtLeast(8)) return false;
        try { return Path.GetPathRoot(Path.GetFullPath(file.Name)) is { Length: > 0 } root && !root.StartsWith(@"\\", StringComparison.Ordinal) && new DriveInfo(root).DriveType == DriveType.Fixed; }
        catch (Exception e) when (e is ArgumentException or IOException or NotSupportedException) { return false; }
    }

    /// <summary>Row i, <paramref name="rowBytes"/> bytes at <paramref name="first"/> + rows[i] * rowBytes of the file, to dst[i * rowBytes..]. <paramref name="rows"/> ascending.</summary>
    public static void Read(SafeFileHandle file, long first, int[] rows, int rowBytes, byte[] dst) => Map(file, first, rows, rowBytes, table =>
    {
        Interlocked.Increment(ref Reads);
        Request(table, rows, rowBytes);
        InPieces(rows.Length, (from, to) => { for (int i = from; i < to; i++) new ReadOnlySpan<byte>((byte*)table + (long)(rows[i] - rows[0]) * rowBytes, rowBytes).CopyTo(dst.AsSpan(i * rowBytes, rowBytes)); });
    });

    /// <summary>Brings the pages of these rows into the system's file cache. Returns when they are there.</summary>
    public static void Prefetch(SafeFileHandle file, long first, int[] rows, int rowBytes) => Map(file, first, rows, rowBytes, table => { Interlocked.Increment(ref Prefetches); Request(table, rows, rowBytes); });

    /// <summary>Runs <paramref name="piece"/> (from, to) over all rows, on several threads when there are many.</summary>
    public static void InPieces(int rows, Action<int, int> piece)
    {
        const int size = 1024;
        if (rows <= 2 * size || OperatingSystem.IsBrowser()) piece(0, rows);
        else Parallel.For(0, (rows + size - 1) / size, p => piece(p * size, Math.Min(rows, (p + 1) * size)));
    }

    private static void Map(SafeFileHandle file, long first, int[] rows, int rowBytes, Action<nint> use)
    {
        long from = first + (long)rows[0] * rowBytes, length = (long)(rows[^1] - rows[0] + 1) * rowBytes, have = RandomAccess.GetLength(file);
        if (from + length > have) throw new EndOfStreamException($"GGUF file ended {from + length - have} bytes short of row {rows[^1]}.");
        using var map = MemoryMappedFile.CreateFromFile(file, null, 0, MemoryMappedFileAccess.Read, HandleInheritability.None, leaveOpen: true);
        using var view = map.CreateViewAccessor(from, length, MemoryMappedFileAccess.Read);
        byte* p = null;
        view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
        try { use((nint)(p + view.PointerOffset)); }
        finally { view.SafeMemoryMappedViewHandle.ReleasePointer(); }
    }

    private static void Request(nint table, int[] rows, int rowBytes)
    {
        const long page = 4096;
        var ranges = new Range[rows.Length]; int n = 0; long last = -1;
        foreach (int row in rows)
        {
            long at = table + (long)(row - rows[0]) * rowBytes, start = at / page, end = (at + rowBytes - 1) / page;
            if (start <= last) start = last + 1;
            if (end < start) continue;
            ranges[n++] = new Range { At = (nint)(start * page), Size = (nuint)((end - start + 1) * page) }; last = end;
        }
        // a hint: when it fails, the pages come one by one as they are touched
        fixed (Range* r = ranges) PrefetchVirtualMemory(-1, (nuint)n, r, 0);
    }

    private struct Range { public nint At; public nuint Size; }

    [DllImport("kernel32")] private static extern int PrefetchVirtualMemory(nint process, nuint count, Range* ranges, uint flags);
}
