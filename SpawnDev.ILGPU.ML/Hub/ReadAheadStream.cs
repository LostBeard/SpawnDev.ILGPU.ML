using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.SpawnJS.Toolbox;

namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>
/// A model file in the browser's cache, for a load that knows which parts it will read and in what order: the parts come in groups through the workers of the range reader, straight into shared memory, and the next groups are
/// on their way while one goes to the graphics card. Read one after another through the stream itself, each part waits for the one before it. Any read that was not announced, and all of them where the page has no shared
/// memory, go to the stream below.
/// </summary>
internal sealed class ReadAheadStream : Stream, IJSReadStream
{
    /// <summary>Off only to measure.</summary>
    internal static bool Enabled = Environment.GetEnvironmentVariable("GGUF_READ_AHEAD") != "0";
    /// <summary>The bytes of a group (a larger part is one alone), and how many groups are on their way or being used at a time.</summary>
    internal static int GroupBytes = 16 << 20, Groups = 3;
    /// <summary>Parts given out of shared memory since the page loaded (tests: the fast way was really taken).</summary>
    internal static int Served;

    private readonly record struct Part(int Group, long At, int Bytes);
    private readonly Stream _below;
    private readonly IRangeReadStream _ranges;
    private readonly CancellationToken _ct;
    private readonly Dictionary<long, Part> _parts = new();                 // by place in the file
    private readonly List<(List<long> At, List<int> Bytes)> _groups = new();
    private readonly Dictionary<int, Task<Uint8Array?>> _coming = new();
    private int _first; private bool _off; private long _pos;

    private ReadAheadStream(Stream below, IRangeReadStream ranges, CancellationToken ct) { _below = below; _ranges = ranges; _ct = ct; }

    /// <summary>
    /// <paramref name="below"/> itself where reading ahead cannot help. <paramref name="tensors"/>: place and size of what will be read, in the order it will be; a tensor is asked for in pieces of <paramref name="piece"/> bytes.
    /// The result does not own <paramref name="below"/>; disposing it ends what is still on its way.
    /// </summary>
    public static Stream Over(Stream below, IEnumerable<(long At, int Bytes)> tensors, int piece, CancellationToken ct)
    {
        if (!Enabled || !OperatingSystem.IsBrowser() || below is not IRangeReadStream ranges || below is not IJSReadStream || !OpfsEntryStream.SharedReads || !SharedArrayBuffer.Supported) return below;
        var s = new ReadAheadStream(below, ranges, ct); long inGroup = 0;
        foreach (var (at, bytes) in tensors)
            for (long done = 0; done < bytes; done += piece)
            {
                int n = (int)Math.Min(piece, bytes - done); if (s._parts.ContainsKey(at + done)) continue;      // two names of one tensor
                if (s._groups.Count == 0 || inGroup + n > GroupBytes) { s._groups.Add((new(), new())); inGroup = 0; }
                s._parts[at + done] = new(s._groups.Count - 1, inGroup, n);
                s._groups[^1].At.Add(at + done); s._groups[^1].Bytes.Add(n); inGroup += n;
            }
        return s._parts.Count < 2 ? below : s;
    }

    public async Task<Uint8Array> ReadUint8ArrayAsync(int count, CancellationToken cancellationToken = default)
    {
        if (!_off && _parts.TryGetValue(_pos, out var part) && part.Bytes == count && part.Group >= _first)
        {
            for (; _first < part.Group; _first++) if (_coming.Remove(_first, out var used)) await EndAsync(used).ConfigureAwait(false);
            for (int g = _first; g < Math.Min(_first + Groups, _groups.Count); g++) if (!_coming.ContainsKey(g)) _coming[g] = _ranges.ReadRangesAsync(_groups[g].At.ToArray(), _groups[g].Bytes.ToArray(), _ct);
            var group = await _coming[_first].WaitAsync(cancellationToken).ConfigureAwait(false);
            if (group != null && SharedReadMemory.IsShared(group))
            {
                Interlocked.Increment(ref Served); _pos += count;
                return group.SubArray(part.At, part.At + count);
            }
            _off = true; await EndAllAsync().ConfigureAwait(false);         // closed for a delete, or without workers that share memory: from here on as if there were no such stream
        }
        _below.Position = _pos; var got = await ((IJSReadStream)_below).ReadUint8ArrayAsync(count, cancellationToken).ConfigureAwait(false);
        _pos += got.Length; return got;
    }

    // what a group's read failed with shows where the group is used; nobody uses this one
    private static async Task EndAsync(Task<Uint8Array?> group) { try { (await group.ConfigureAwait(false))?.Dispose(); } catch { } }
    private async Task EndAllAsync() { var all = _coming.Values.ToArray(); _coming.Clear(); foreach (var g in all) await EndAsync(g).ConfigureAwait(false); }

    public override async ValueTask DisposeAsync() { _off = true; await EndAllAsync().ConfigureAwait(false); GC.SuppressFinalize(this); }
    protected override void Dispose(bool disposing) { if (disposing && !_off) { _off = true; _ = EndAllAsync(); } base.Dispose(disposing); }

    public bool CanReadSync => ((IJSReadStream)_below).CanReadSync;
    public Uint8Array ReadUint8Array(int count) { _below.Position = _pos; var got = ((IJSReadStream)_below).ReadUint8Array(count); _pos += got.Length; return got; }
    public override int Read(byte[] buffer, int offset, int count) { _below.Position = _pos; int got = _below.Read(buffer, offset, count); _pos += got; return got; }
    public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default) { _below.Position = _pos; int got = await _below.ReadAsync(buffer, cancellationToken).ConfigureAwait(false); _pos += got; return got; }
    public override Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken cancellationToken) => ReadAsync(buffer.AsMemory(offset, count), cancellationToken).AsTask();
    public override bool CanRead => true; public override bool CanSeek => true; public override bool CanWrite => false;
    public override long Length => _below.Length;
    public override long Position { get => _pos; set => _pos = value; }
    public override long Seek(long offset, SeekOrigin origin) => _pos = origin switch { SeekOrigin.Begin => offset, SeekOrigin.Current => _pos + offset, _ => Length + offset };
    public override void Flush() { }
    public override void SetLength(long value) => throw new NotSupportedException();
    public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
}
