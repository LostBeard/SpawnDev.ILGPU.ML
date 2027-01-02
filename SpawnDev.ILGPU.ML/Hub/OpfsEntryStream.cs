using System.Collections.Concurrent;
using SpawnDev.SpawnJS;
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
    /// cannot do it (any more): the caller reads the ranges one by one then. The caller disposes the result, and uses neither it nor a view of it afterwards: its memory is written by a later read then.
    /// <para>The array may lie in shared memory (a SharedArrayBuffer), where several workers can write it at once. Copying it into another array or into .NET, and WebGPU's writeBuffer, take that; a Blob, a TextDecoder and
    /// crypto.subtle refuse it.</para></summary>
    Task<Uint8Array?> ReadRangesAsync(long[] offsets, int count, CancellationToken cancellationToken = default);

    /// <summary><paramref name="counts"/>[i] bytes at <paramref name="offsets"/>[i], one range after another in the order given, without gaps; null as above. Calls may overlap, and the array is the caller's alone. What
    /// belongs together should come in one call: 40 calls with 180 ranges of 0.45 MB took 75 ms in Chrome, 120 calls with the same ranges 86.</summary>
    Task<Uint8Array?> ReadRangesAsync(long[] offsets, int[] counts, CancellationToken cancellationToken = default) => Task.FromResult<Uint8Array?>(null);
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

    /// <summary>Ranges come in shared memory where the page has it: the workers write into one array instead of sending theirs to be put together, less than half the time for experts. Off only to measure.</summary>
    internal static bool SharedReads = true;

    /// <summary>Whether ranges come through sync access handles (true) or Blob slices (false: no support, or a file is locked by someone else); null before the first range.</summary>
    internal bool? UsesSyncAccess { get { var r = _reader; return r is { IsCompletedSuccessfully: true } ? r.Result.Reader.UsesSyncAccess : null; } }

    /// <summary>The part files, or null once the entry is closed for ranges.</summary>
    internal IReadOnlyList<FileSystemFileHandle>? Files => _files?.OfType<FileSystemFileHandle>().ToList();

    private readonly object _gate = new();
    private readonly List<OpfsRangeGroup> _groups = new();      // readers over this entry and others: they lock its files too
    private List<SpawnJSObject>? _files;   // handles, or Files of the user that there are no handles of; null: closed for ranges
    private Task<OpenModel>? _reader;

    /// <summary>Takes the part files' handles, or Files, in order, and gives them back when it is disposed.</summary>
    public OpfsEntryStream(SpawnJSRuntime js, Blob whole, IEnumerable<SpawnJSObject> files, string id) : base(whole) { Js = js; Id = id; _files = [.. files]; Open[this] = id; }

    internal SpawnJSRuntime Js { get; }
    /// <summary>Directory and key: the entry's path in the origin's storage.</summary>
    internal string Id { get; }

    /// <summary>The name of the lock (<see cref="PageLock"/>) that every page whose range reader is open over an entry shares, and that is taken alone to delete it.</summary>
    internal static string UseLock(string id) => "SpawnDev.ILGPU.ML reads " + id;

    public Task<Uint8Array?> ReadRangesAsync(long[] offsets, int count, CancellationToken cancellationToken = default) => ReadRangesAsync(offsets, Alike(count, offsets.Length), cancellationToken);
    public Task<Uint8Array?> ReadRangesAsync(long[] offsets, int[] counts, CancellationToken cancellationToken = default) => ReadAsync(r => Read(r, offsets, counts), cancellationToken);
    internal static int[] Alike(int count, int ranges) { var counts = new int[ranges]; System.Array.Fill(counts, count); return counts; }
    internal static Task<Uint8Array> Read(OPFSRangeReader reader, long[] offsets, int[] counts) => SharedReads ? SharedReadMemory.ReadAsync(reader, offsets, counts) : reader.ReadRangesAsync(offsets, counts, false);

    private async Task<Uint8Array?> ReadAsync(Func<OPFSRangeReader, Task<Uint8Array>> read, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        Task<OpenModel> opening;
        lock (_gate)
        {
            if (_files == null) return null;
            opening = _reader ??= OpenModel.OpenAsync(Js, _files, Id);
        }
        try
        {
            var got = await read((await opening.ConfigureAwait(false)).Reader).ConfigureAwait(false);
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
        Task<OpenModel>? reader; List<SpawnJSObject>? files; OpfsRangeGroup[] groups; bool any = false;
        lock (_gate) { reader = _reader; files = _files; groups = _groups.ToArray(); _reader = null; _files = null; _groups.Clear(); }
        Open.TryRemove(this, out _);
        foreach (var g in groups) any |= await g.CloseAsync().ConfigureAwait(false);
        if (reader != null) try { await (await reader.ConfigureAwait(false)).CloseAsync().ConfigureAwait(false); } catch { /* it never opened */ }
        if (files != null) foreach (var f in files) f.Dispose();
        return any || reader != null;
    }

    /// <summary>A reader over several entries is closed with the first of them. False: this one is closed for ranges already, or its files are of the other kind (handles and Files do not go into one reader).</summary>
    internal bool Join(OpfsRangeGroup group, List<SpawnJSObject> files)
    {
        lock (_gate)
        {
            if (_files == null || files.Count > 0 && _files.Count > 0 && files[0] is FileSystemFileHandle != _files[0] is FileSystemFileHandle) return false;
            _groups.Add(group); files.AddRange(_files); return true;
        }
    }
    internal void Leave(OpfsRangeGroup group) { lock (_gate) _groups.Remove(group); }

    protected override void Dispose(bool disposing)
    {
        if (disposing) _ = CloseReaderAsync();
        base.Dispose(disposing);
    }
}

/// <summary>
/// One range reader over the part files of several entries, the files of a split model, as one address space in their order: ranges from any of them come in one array, with nothing copied together afterwards. It locks
/// all files it has read, so it closes as soon as ONE of its entries closes for a delete (<see cref="OpfsEntryStream.CloseReadersAsync"/>), and reads nothing from then on.
/// </summary>
internal sealed class OpfsRangeGroup
{
    private readonly object _gate = new();
    private readonly OpfsEntryStream[] _entries;
    private List<SpawnJSObject>? _files = new();      // the entries' files, theirs to dispose; null: closed
    private Task<OpenModel>? _reader;

    private OpfsRangeGroup(OpfsEntryStream[] entries) => _entries = entries;

    /// <summary>Null when a stream is no entry of the browser's cache, or closed for ranges.</summary>
    public static OpfsRangeGroup? Over(IReadOnlyList<Stream> streams)
    {
        var entries = streams.OfType<OpfsEntryStream>().ToArray(); if (entries.Length != streams.Count) return null;
        var group = new OpfsRangeGroup(entries);
        foreach (var e in entries) if (!e.Join(group, group._files!)) { foreach (var j in entries) j.Leave(group); return null; }
        return group;
    }

    /// <summary>Offsets count from the first entry's first byte, over all of them; null once it is closed.</summary>
    public Task<Uint8Array?> ReadRangesAsync(long[] offsets, int[] counts, CancellationToken cancellationToken) => ReadAsync(r => OpfsEntryStream.Read(r, offsets, counts), cancellationToken);
    /// <inheritdoc cref="ReadRangesAsync(long[], int[], CancellationToken)"/>
    public Task<Uint8Array?> ReadRangesAsync(long[] offsets, int count, CancellationToken cancellationToken) => ReadRangesAsync(offsets, OpfsEntryStream.Alike(count, offsets.Length), cancellationToken);

    private async Task<Uint8Array?> ReadAsync(Func<OPFSRangeReader, Task<Uint8Array>> read, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested(); Task<OpenModel> opening;
        lock (_gate) { if (_files == null) return null; opening = _reader ??= OpenModel.OpenAsync(_entries[0].Js, _files, _entries.Select(e => e.Id).ToArray()); }
        try
        {
            var got = await read((await opening.ConfigureAwait(false)).Reader).ConfigureAwait(false);
            Interlocked.Increment(ref OpfsEntryStream.RangeCalls); return got;
        }
        catch (ObjectDisposedException) { return null; }
    }

    /// <summary>True when a reader was open; its locks go shortly after.</summary>
    public async Task<bool> CloseAsync()
    {
        Task<OpenModel>? reader; lock (_gate) { reader = _reader; _reader = null; _files = null; }
        foreach (var e in _entries) e.Leave(this);
        if (reader != null) try { await (await reader.ConfigureAwait(false)).CloseAsync().ConfigureAwait(false); } catch { /* it never opened */ }
        return reader != null;
    }
}

/// <summary>An open range reader and the locks that say so to other pages: Safari 26 and iOS would let them delete the files under it.</summary>
internal sealed class OpenModel
{
    private readonly List<IAsyncDisposable> _uses;
    private OpenModel(OPFSRangeReader reader, List<IAsyncDisposable> uses) { Reader = reader; _uses = uses; }
    public OPFSRangeReader Reader { get; }

    public static async Task<OpenModel> OpenAsync(SpawnJSRuntime js, IReadOnlyList<SpawnJSObject> files, params string[] ids)
    {
        if (files is [SpawnDev.SpawnJS.JSObjects.File, ..]) return new(OPFSRangeReader.Open([.. files.Cast<SpawnDev.SpawnJS.JSObjects.File>()]), []);      // nothing of the browser's storage, so nothing another page could delete
        var uses = new List<IAsyncDisposable>();
        try
        {
            foreach (var id in ids) if (await PageLock.TryAsync(js, OpfsEntryStream.UseLock(id), shared: true).ConfigureAwait(false) is { } use) uses.Add(use);      // null: a page is deleting it now, and the reader will say that
            return new(await OPFSRangeReader.Open([.. files.Cast<FileSystemFileHandle>()]).ConfigureAwait(false), uses);
        }
        catch { await EndAsync(uses).ConfigureAwait(false); throw; }
    }

    public async Task CloseAsync() { try { Reader.Dispose(); } finally { await EndAsync(_uses).ConfigureAwait(false); } }
    private static async Task EndAsync(List<IAsyncDisposable> uses) { foreach (var use in uses) await use.DisposeAsync().ConfigureAwait(false); uses.Clear(); }
}
