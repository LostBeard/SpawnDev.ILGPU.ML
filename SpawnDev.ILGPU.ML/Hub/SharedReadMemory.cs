using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.SpawnJS.Toolbox;

namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>
/// Shared memory that range reads of the browser's cache write into, one read after another. Every worker that wrote into a SharedArrayBuffer keeps it until its own next garbage collection, which hardly ever comes: with a new one for
/// every read Chrome held 17 GB after 82 reads of 200 MB and then refused more ("Array buffer allocation failed", 2026-12-23; tools/browser-probes/shared_garbage_probe.js). Qwen4 reads some MB a token and gigabytes for a prompt.
/// The array a read gives is a lease: disposing it gives its memory back for the next read, so nothing may use it or a view of it afterwards. Memory of a read that failed never comes back: other workers may still be writing into it.
/// </summary>
internal static class SharedReadMemory
{
    /// <summary>The largest read that comes in shared memory. A larger one is collected by one worker in memory of its own: slower, but the browser gives that back.</summary>
    public const long Largest = 64L << 20;
    private const long Smallest = 1L << 20;
    private const int KeptOfASize = 2;      // two reads at the same time are common (a token's experts beside its n-gram rows), more are not

    private static readonly Dictionary<long, Stack<SharedArrayBuffer>> Free = new();
    /// <summary>Buffers made since the page loaded, and those that were not used again because their read had failed (tests).</summary>
    internal static int Made, Dropped;
    /// <summary>How many buffers wait for a read of <paramref name="bytes"/> bytes (tests: the ones before may have left some).</summary>
    internal static int Kept(long bytes)
    {
        long size = Smallest; while (size < bytes) size *= 2;
        lock (Free) return Free.TryGetValue(size, out var kept) ? kept.Count : 0;
    }

    private static SharedArrayBuffer Rent(long bytes, out long size)
    {
        size = Smallest; while (size < bytes) size *= 2;
        lock (Free) if (Free.TryGetValue(size, out var kept) && kept.Count > 0) return kept.Pop();
        Interlocked.Increment(ref Made); return new SharedArrayBuffer(size);
    }

    private static void GiveBack(SharedArrayBuffer buffer, long size)
    {
        lock (Free)
        {
            if (!Free.TryGetValue(size, out var kept)) Free[size] = kept = new();
            if (kept.Count < KeptOfASize) { kept.Push(buffer); return; }
        }
        buffer.Dispose();
    }

    /// <summary><paramref name="counts"/>[i] bytes at <paramref name="offsets"/>[i] of <paramref name="reader"/>'s files, one after another.</summary>
    public static async Task<Uint8Array> ReadAsync(OPFSRangeReader reader, long[] offsets, int[] counts)
    {
        long total = 0; foreach (int c in counts) total += c;
        if (total == 0 || total > Largest || !reader.CanShare) return await reader.ReadRangesAsync(offsets, counts, false).ConfigureAwait(false);
        var buffer = Rent(total, out long size); bool whole = false;
        try
        {
            var got = await reader.ReadRangesAsync(offsets, counts, buffer).ConfigureAwait(false);
            whole = reader.UsesSyncAccess;      // no: a worker failed, and the bytes came another way, in an array of their own
            if (!whole) return got;
            got.Dispose(); return new Lease(buffer, size, total);
        }
        finally { if (!whole) { Interlocked.Increment(ref Dropped); buffer.Dispose(); } }
    }

    /// <summary>Whether a read's bytes lie in this memory: the workers wrote them there themselves.</summary>
    internal static bool IsShared(Uint8Array read) => read is Lease;

    private sealed class Lease(SharedArrayBuffer buffer, long size, long bytes) : Uint8Array(buffer, 0, bytes)
    {
        private SharedArrayBuffer? _buffer = buffer;
        protected override void Dispose(bool disposing)
        {
            var mine = _buffer; _buffer = null; base.Dispose(disposing);
            if (disposing && mine != null) GiveBack(mine, size);        // one that was forgotten is the garbage collector's
        }
    }
}
