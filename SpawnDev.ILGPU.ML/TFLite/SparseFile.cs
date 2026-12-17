namespace SpawnDev.ILGPU.ML.TFLite;

/// <summary>Bytes a parse needed and the <see cref="SparseFile"/> does not hold yet.</summary>
internal sealed class MissingBytesException(IEnumerable<(int Offset, int Length)> ranges) : Exception("bytes of the file that are not loaded yet")
{
    public List<(int Offset, int Length)> Ranges { get; } = ranges.ToList();
}

/// <summary>
/// The parts of a file a parser has asked for. Reading anything else throws <see cref="MissingBytesException"/>; the loader fetches those bytes (async: a browser's
/// stream cannot read synchronously) and parses again. A FlatBuffers model is a few KB of tables among its weights, so the weights never enter .NET memory.
/// </summary>
internal sealed class SparseFile(long length)
{
    private const int PageBits = 12, PageSize = 1 << PageBits;
    private readonly Dictionary<int, byte[]> _pages = new();

    public int Length { get; } = length <= int.MaxValue ? (int)length : throw new NotSupportedException($"a FlatBuffers file is at most 2 GB, this one is {length:N0} bytes");

    /// <summary>What is held, in bytes.</summary>
    public long HeldBytes => (long)_pages.Count * PageSize;

    public byte this[int offset]
    {
        get
        {
            if ((uint)offset >= (uint)Length) throw new InvalidDataException($"offset {offset} is outside the file's {Length} bytes (a truncated download?)");
            return _pages.TryGetValue(offset >> PageBits, out var page) ? page[offset & (PageSize - 1)] : throw new MissingBytesException(new[] { (offset, 1) });
        }
    }

    /// <summary>A copy of a range.</summary>
    public byte[] Read(int offset, int count)
    {
        if (offset < 0 || count < 0 || (long)offset + count > Length) throw new InvalidDataException($"range {offset} + {count} is outside the file's {Length} bytes (a truncated download?)");
        var result = new byte[count];
        for (int done = 0; done < count;)
        {
            int at = offset + done, inPage = at & (PageSize - 1), n = Math.Min(PageSize - inPage, count - done);
            if (!_pages.TryGetValue(at >> PageBits, out var page)) throw new MissingBytesException(new[] { (offset, count) });
            Array.Copy(page, inPage, result, done, n);
            done += n;
        }
        return result;
    }

    /// <summary>Fetches the pages of a range that are not held. Returns how many were new.</summary>
    public async Task<int> LoadAsync(Stream stream, int offset, int count, CancellationToken ct)
    {
        int added = 0, first = Math.Max(0, offset) >> PageBits, last = (int)(Math.Min((long)offset + Math.Max(1, count), Length) - 1) >> PageBits;
        for (int p = first; p <= last; p++)
        {
            if (_pages.ContainsKey(p)) continue;
            int run = p; while (run < last && !_pages.ContainsKey(run + 1)) run++;   // neighbours in one read
            int start = p << PageBits, size = Math.Min((run + 1) << PageBits, Length) - start;
            var bytes = await ReadExactlyAsync(stream, start, size, ct).ConfigureAwait(false);
            for (int q = p; q <= run; q++)
            {
                var page = new byte[PageSize];
                int at = (q - p) << PageBits; Array.Copy(bytes, at, page, 0, Math.Min(PageSize, size - at));
                _pages[q] = page; added++;
            }
            p = run;
        }
        return added;
    }

    /// <summary>One range of a seekable stream, with ReadAsync only.</summary>
    public static async Task<byte[]> ReadExactlyAsync(Stream stream, long offset, int count, CancellationToken ct)
    {
        stream.Seek(offset, SeekOrigin.Begin);
        var bytes = new byte[count];
        for (int done = 0; done < count;)
        {
            int n = await stream.ReadAsync(bytes.AsMemory(done), ct).ConfigureAwait(false);
            if (n == 0) throw new EndOfStreamException($"the file ended {count - done} bytes early");
            done += n;
        }
        return bytes;
    }
}
