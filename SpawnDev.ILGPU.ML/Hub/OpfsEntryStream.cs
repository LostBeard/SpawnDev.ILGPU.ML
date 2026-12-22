using System.Collections.Concurrent;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.SpawnJS.Toolbox;

namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>
/// A stream that can read many small ranges in one call. A browser stream has one position and pays 0.2 to 2 ms a read, whatever its size: rows picked out of a large table
/// (Qwen4's n-gram embeddings: 16 rows of 72 bytes a token) took 35 s for a 2,048-token prompt that way.
/// </summary>
public interface IRangeReadStream
{
    /// <summary>The <paramref name="count"/> bytes at each of <paramref name="offsets"/> (positions of this stream, any order), one after another in that order; null when this stream
    /// cannot do it (any more): the caller reads the ranges one by one then. The caller disposes the result.</summary>
    Task<Uint8Array?> ReadRangesAsync(long[] offsets, int count, CancellationToken cancellationToken = default);
}

/// <summary>
/// A complete <see cref="OpfsModelCache"/> entry stored in parts: read front to back as one Blob over the part files, and in many small ranges through an
/// <see cref="OPFSRangeReader"/>, opened at the first such read. An open reader LOCKS the files it has read: they cannot be deleted. The cache closes the readers of an entry before it
/// removes it (<see cref="CloseReadersAsync"/>); the stream's other reads are not affected by that.
/// </summary>
internal sealed class OpfsEntryStream : BlobStream, IRangeReadStream
{
    // every open entry stream of this page by directory and key: another cache instance may be the one that deletes
    private static readonly ConcurrentDictionary<OpfsEntryStream, string> Open = new();

    /// <summary>Calls answered by a range reader since the page loaded (tests: the fast way was really taken).</summary>
    internal static int RangeCalls;

    /// <summary>Whether ranges come through sync access handles (true) or Blob slices (false: no support, or a file is locked by someone else); null before the first range.</summary>
    internal bool? UsesSyncAccess { get { var r = _reader; return r is { IsCompletedSuccessfully: true } ? r.Result.UsesSyncAccess : null; } }

    /// <summary>The part files, or null once the entry is closed for ranges.</summary>
    internal IReadOnlyList<FileSystemFileHandle>? Files => _handles;

    private readonly object _gate = new();
    private List<FileSystemFileHandle>? _handles;   // null: closed for ranges
    private Task<OPFSRangeReader>? _reader;

    /// <summary>Takes the part files' handles, in order, and gives them back when it is disposed.</summary>
    public OpfsEntryStream(Blob whole, List<FileSystemFileHandle> handles, string id) : base(whole) { _handles = handles; Open[this] = id; }

    public async Task<Uint8Array?> ReadRangesAsync(long[] offsets, int count, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        Task<OPFSRangeReader> opening;
        lock (_gate)
        {
            if (_handles == null) return null;
            opening = _reader ??= OPFSRangeReader.Open(_handles);
        }
        try
        {
            var got = await (await opening.ConfigureAwait(false)).ReadRangesAsync(offsets, count).ConfigureAwait(false);
            Interlocked.Increment(ref RangeCalls);
            return got;
        }
        catch (ObjectDisposedException) { return null; }                                     // closed for a delete meanwhile
    }

    /// <summary>Closes the range readers of the entries whose id fits, so that their files can be deleted; true when one was open. The locks go shortly after.</summary>
    public static async Task<bool> CloseReadersAsync(Func<string, bool> fits)
    {
        bool any = false;
        foreach (var (stream, id) in Open.ToArray()) if (fits(id)) any |= await stream.CloseReaderAsync().ConfigureAwait(false);
        return any;
    }

    private async Task<bool> CloseReaderAsync()
    {
        Task<OPFSRangeReader>? reader; List<FileSystemFileHandle>? handles;
        lock (_gate) { reader = _reader; handles = _handles; _reader = null; _handles = null; }
        Open.TryRemove(this, out _);
        if (reader != null) try { (await reader.ConfigureAwait(false)).Dispose(); } catch { /* it never opened */ }
        if (handles != null) foreach (var h in handles) h.Dispose();
        return reader != null;
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing) _ = CloseReaderAsync();
        base.Dispose(disposing);
    }
}
