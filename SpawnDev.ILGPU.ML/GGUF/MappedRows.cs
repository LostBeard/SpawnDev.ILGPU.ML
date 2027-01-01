using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace SpawnDev.ILGPU.ML.GGUF;

/// <summary>
/// Thousands of small rows out of a big file (Qwen4's n-gram table: 16 rows of 72 bytes a token, out of 11.5 GB). On Windows a read costs 7 us even when its page is in the file cache, and a
/// mapped page costs next to nothing; PrefetchVirtualMemory asks the disk for all pages that are missing in one call, where touching them one by one would be a disk access each. 96,000 rows on NV1080
/// (4 cores, SATA SSD), decoded: 0.24 s from the file cache instead of 0.74, and 1.55 s from the disk instead of 1.8 (128 reads in flight).
/// The mapping lives for one call: nothing keeps the file open afterwards, and the pages stay in the system's file cache, not in this process.
/// Nothing here touches a mapped page itself. When its bytes cannot be read (a bad sector, a drive that is gone) that is the end of the process, no exception: ReadProcessMemory copies them instead, 0.5 us a
/// row, and fails with an error code. Tried on 2026-12-22 with a file system of our own whose file has a half that cannot be read (Windows calls such a drive "fixed", so the kind of drive says nothing).
/// </summary>
internal static unsafe class MappedRows
{
    /// <summary>Fewer rows than this are read one by one: a mapping has its price too.</summary>
    public const int Least = 256;

    /// <summary>A/B: false = every row is a read of its own (env GGUF_MAPPED_ROWS=0).</summary>
    internal static bool Enabled = Environment.GetEnvironmentVariable("GGUF_MAPPED_ROWS") != "0";

    /// <summary>Calls of <see cref="Read"/> and <see cref="Prefetch"/> so far (tests).</summary>
    internal static int Reads, Prefetches;

    /// <summary>Whether rows of this source can come through a mapping: a file, on Windows, and room for a view of many GB.</summary>
    public static bool Serves(FileStream? file) => Enabled && file != null && Environment.Is64BitProcess && OperatingSystem.IsWindowsVersionAtLeast(8);

    /// <summary>Row i, <paramref name="rowBytes"/> bytes at <paramref name="first"/> + rows[i] * rowBytes of the file, to dst[i * rowBytes..]. <paramref name="rows"/> ascending. False when a row could not
    /// be read this way: read the file, which works or says why not.</summary>
    public static bool Read(SafeFileHandle file, long first, int[] rows, int rowBytes, byte[] dst) => Map(file, first, rows, rowBytes, table =>
    {
        Request(table, rows, rowBytes);
        if (!Copy(table, rows, rowBytes, dst)) return false;
        Interlocked.Increment(ref Reads);
        return true;
    });

    /// <summary>Brings the pages of these rows into the system's file cache. Returns when they are there.</summary>
    public static void Prefetch(SafeFileHandle file, long first, int[] rows, int rowBytes) => Map(file, first, rows, rowBytes, table => { Request(table, rows, rowBytes); Interlocked.Increment(ref Prefetches); return true; });

    /// <summary>The rows from memory at <paramref name="table"/> (row rows[0]) on; false when any of it cannot be read.</summary>
    internal static bool Copy(nint table, int[] rows, int rowBytes, byte[] dst)
    {
        int failed = 0;
        InPieces(rows.Length, (from, to) =>
        {
            fixed (byte* d = dst)
                for (int i = from; i < to && Volatile.Read(ref failed) == 0; i++)
                {
                    nuint got = 0;
                    if (ReadProcessMemory(-1, table + (nint)((long)(rows[i] - rows[0]) * rowBytes), d + (long)i * rowBytes, (nuint)rowBytes, &got) == 0 || got != (nuint)rowBytes) Volatile.Write(ref failed, 1);
                }
        });
        return failed == 0;
    }

    /// <summary>Runs <paramref name="piece"/> (from, to) over all rows, on several threads when there are more than two pieces of <paramref name="size"/>.</summary>
    public static void InPieces(int rows, Action<int, int> piece, int size = 1024)
    {
        if (rows <= 2 * size || OperatingSystem.IsBrowser()) piece(0, rows);
        else Parallel.For(0, (rows + size - 1) / size, p => piece(p * size, Math.Min(rows, (p + 1) * size)));
    }

    private static bool Map(SafeFileHandle file, long first, int[] rows, int rowBytes, Func<nint, bool> use)
    {
        long from = first + (long)rows[0] * rowBytes, length = (long)(rows[^1] - rows[0] + 1) * rowBytes, have = RandomAccess.GetLength(file);
        if (from + length > have) throw new EndOfStreamException($"GGUF file ended {from + length - have} bytes short of row {rows[^1]}.");
        try
        {
            using var map = MemoryMappedFile.CreateFromFile(file, null, 0, MemoryMappedFileAccess.Read, HandleInheritability.None, leaveOpen: true);
            using var view = map.CreateViewAccessor(from, length, MemoryMappedFileAccess.Read);
            byte* p = null;
            view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
            try { return use((nint)(p + view.PointerOffset)); }
            finally { view.SafeMemoryMappedViewHandle.ReleasePointer(); }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException) { return false; }   // a file system that does not map files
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
        // a hint: when it fails, the pages come one by one as they are read
        fixed (Range* r = ranges) PrefetchVirtualMemory(-1, (nuint)n, r, 0);
    }

    private struct Range { public nint At; public nuint Size; }

    [DllImport("kernel32")] private static extern int ReadProcessMemory(nint process, nint from, byte* to, nuint size, nuint* got);
    [DllImport("kernel32")] private static extern int PrefetchVirtualMemory(nint process, nuint count, Range* ranges, uint flags);
}
