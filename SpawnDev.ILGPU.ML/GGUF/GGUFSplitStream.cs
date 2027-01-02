using System.Globalization;
using System.Text.RegularExpressions;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.SpawnJS.Toolbox;

namespace SpawnDev.ILGPU.ML.GGUF;

/// <summary>
/// All files of a split GGUF model (<c>name-00001-of-00003.gguf</c> ..., llama.cpp's gguf-split naming) as ONE seekable
/// stream: the files end to end, in order. Every file of a split model is a complete GGUF with its own header, and its
/// tensor offsets count from its own data section; <see cref="GGUFParser.ParseHeaderAsync"/> recognises this stream, reads
/// every header and returns one model whose offsets address this stream. A tensor therefore has one absolute offset
/// whichever file holds it, and everything downstream (uploads, the tied-weight dedup key, row reads) works unchanged;
/// with offsets per file, two tensors in different files could share one.
/// <para><see cref="OpenFile"/> opens a model from a path (split or not); <see cref="OpenAsync"/> from any source that opens
/// files by name (a browser hub); <see cref="Create"/> combines streams the caller already has.</para>
/// </summary>
public class GGUFSplitStream : Stream
{
    private static readonly Regex PartName = new(@"^(?<stem>.*)-(?<no>[0-9]{5})-of-(?<count>[0-9]{5})\.gguf$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    private readonly Stream[] _parts;
    private readonly long[] _starts;   // _starts[i] = position of part i's first byte; one more entry: the total length
    private readonly bool _leaveOpen;
    private protected long Pos;

    private protected GGUFSplitStream(Stream[] parts, bool leaveOpen)
    {
        _parts = parts; _leaveOpen = leaveOpen;
        _starts = new long[parts.Length + 1];
        for (int i = 0; i < parts.Length; i++) _starts[i + 1] = _starts[i] + parts[i].Length;
    }

    /// <summary>Combine the files of a split model, in order. The result owns them unless <paramref name="leaveOpen"/>. When every
    /// part is a JS-backed stream the result is one too, so a browser upload stays zero-copy.</summary>
    public static GGUFSplitStream Create(IReadOnlyList<Stream> parts, bool leaveOpen = false)
    {
        if (parts.Count == 0) throw new ArgumentException("a split model has at least one file", nameof(parts));
        foreach (var p in parts) if (!p.CanSeek) throw new ArgumentException("every file of a split model must be a seekable stream", nameof(parts));
        var a = parts.ToArray();
        return a.All(p => p is IJSReadStream) ? new JSGGUFSplitStream(a, leaveOpen) : new GGUFSplitStream(a, leaveOpen);
    }

    /// <summary>The file names of the model <paramref name="fileName"/> belongs to, in order: just itself, unless the name is one file
    /// of a split model (any of them). Works on paths and URLs without a query. Files that are named or kept otherwise are written one after another with a <c>|</c> between them
    /// (<c>model-00001-of-00002.gguf|ngram/table.gguf</c>), which goes wherever the name of a model's file does.</summary>
    public static string[] PartNames(string fileName)
    {
        if (fileName.Contains('|'))
            return fileName.Split('|', StringSplitOptions.TrimEntries) is var given && given.All(n => n.Length > 0) ? given : throw new ArgumentException($"a file without a name in '{fileName}'", nameof(fileName));
        var m = PartName.Match(fileName);
        if (!m.Success) return new[] { fileName };
        int count = int.Parse(m.Groups["count"].Value, CultureInfo.InvariantCulture);
        if (count < 1) return new[] { fileName };
        var names = new string[count];
        for (int i = 0; i < count; i++) names[i] = $"{m.Groups["stem"].Value}-{i + 1:D5}-of-{count:D5}{fileName[^5..]}";
        return names;
    }

    /// <summary>Open a .gguf from disk for loading: a plain <see cref="FileStream"/>, or for one file of a split model (any of them) all of
    /// its files as one stream. Unbuffered: weights are read in large chunks and rows at their exact size.</summary>
    public static Stream OpenFile(string path)
    {
        var names = PartNames(path);
        var missing = names.Where(n => !System.IO.File.Exists(n)).ToArray();
        if (missing.Length > 0)
            throw new FileNotFoundException(names.Length == 1 ? $"GGUF file not found: {path}"
                : $"{missing.Length} of the {names.Length} files of this split GGUF model are missing: {string.Join(", ", missing)}. Files with other names are given one after another, with a | between them.", missing[0]);
        var parts = new List<Stream>();
        try
        {
            foreach (var n in names)
                parts.Add(new FileStream(n, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 0, useAsync: true));
            return parts.Count == 1 ? parts[0] : Create(parts);
        }
        catch { foreach (var p in parts) p.Dispose(); throw; }
    }

    /// <summary>Open a model by file name through <paramref name="open"/> (e.g. a hub source's OpenAsync): all of its files when the name is one
    /// file of a split model, otherwise the one stream unchanged. The files are opened one after another.
    /// A buffer belongs around each file, in <paramref name="open"/>: around the whole it hides that the model has several files, and the parser says "file 1 of 3".</summary>
    public static async Task<Stream> OpenAsync(string fileName, Func<string, Task<Stream>> open)
    {
        var parts = new List<Stream>();
        try
        {
            foreach (var n in PartNames(fileName)) parts.Add(await open(n).ConfigureAwait(false));
            return parts.Count == 1 ? parts[0] : Create(parts);
        }
        catch { foreach (var p in parts) p.Dispose(); throw; }
    }

    /// <summary>The model's files, in order.</summary>
    public IReadOnlyList<Stream> Parts => _parts;
    /// <summary>Position of file <paramref name="part"/>'s first byte in this stream.</summary>
    public long PartStart(int part) => _starts[part];

    /// <summary>The file that holds <paramref name="position"/>, the offset in it and the bytes left there. Part is -1 at the end.</summary>
    public (int Part, long Offset, long Left) Locate(long position)
    {
        for (int i = 0; i < _parts.Length; i++)
            if (position < _starts[i + 1]) return (i, position - _starts[i], _starts[i + 1] - position);
        return (-1, 0, 0);
    }

    // Positions the file that holds Pos and caps the count at its end (a tensor never crosses files; a header read may ask past the end).
    private protected (Stream Part, int Count) Here(int count)
    {
        var (part, offset, left) = Locate(Pos);
        if (part < 0 || count <= 0) return (Null, 0);
        var s = _parts[part];
        if (s.Position != offset) s.Position = offset;
        return (s, (int)Math.Min(count, left));
    }

    public override bool CanRead => true;
    public override bool CanSeek => true;
    public override bool CanWrite => false;
    public override long Length => _starts[^1];
    public override long Position { get => Pos; set => Seek(value, SeekOrigin.Begin); }

    public override long Seek(long offset, SeekOrigin origin)
    {
        long p = origin switch { SeekOrigin.Begin => offset, SeekOrigin.Current => Pos + offset, _ => Length + offset };
        if (p < 0) throw new IOException("seek before the start of the stream");
        return Pos = p;
    }

    public override int Read(Span<byte> buffer)
    {
        var (s, n) = Here(buffer.Length);
        int got = n == 0 ? 0 : s.Read(buffer[..n]);
        Pos += got;
        return got;
    }
    public override int Read(byte[] buffer, int offset, int count) => Read(buffer.AsSpan(offset, count));

    public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
    {
        var (s, n) = Here(buffer.Length);
        int got = n == 0 ? 0 : await s.ReadAsync(buffer[..n], cancellationToken).ConfigureAwait(false);
        Pos += got;
        return got;
    }
    public override Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken cancellationToken)
        => ReadAsync(buffer.AsMemory(offset, count), cancellationToken).AsTask();

    public override void Flush() { }
    public override void SetLength(long value) => throw new NotSupportedException();
    public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();

    protected override void Dispose(bool disposing)
    {
        if (disposing && !_leaveOpen) foreach (var p in _parts) p.Dispose();
        base.Dispose(disposing);
    }

    private sealed class JSGGUFSplitStream(Stream[] parts, bool leaveOpen) : GGUFSplitStream(parts, leaveOpen), IJSReadStream, Hub.IRangeReadStream
    {
        /// <summary>From the reader over all files (see the other overload): a file must not have two, since where a browser has no read-only handles the first one locks it for the other. Files that are not in the browser's cache:
        /// ranges inside one of them (the rows of one tensor always are) go to that file, spread ones give null.</summary>
        public async Task<Uint8Array?> ReadRangesAsync(long[] offsets, int count, CancellationToken cancellationToken = default)
        {
            if (offsets.Length == 0) return new Uint8Array(0);
            if (Group is { } group) return await group.ReadRangesAsync(offsets, count, cancellationToken).ConfigureAwait(false);
            var (part, first, _) = Locate(offsets[0]);
            if (part < 0 || Parts[part] is not Hub.IRangeReadStream file) return null;
            long start = offsets[0] - first, length = Parts[part].Length;
            var inFile = new long[offsets.Length];
            for (int i = 0; i < offsets.Length; i++)
            {
                inFile[i] = offsets[i] - start;
                if (inFile[i] < 0 || inFile[i] + count > length) return null;
            }
            return await file.ReadRangesAsync(inFile, count, cancellationToken).ConfigureAwait(false);
        }

        private Hub.OpfsRangeGroup? _group; private bool _grouped;
        private Hub.OpfsRangeGroup? Group { get { if (!_grouped) { _grouped = true; _group = Hub.OpfsRangeGroup.Over(Parts); } return _group; } }

        /// <summary>Ranges of any of the model's files in one array, in the order given: one reader over all files, so nothing is put together afterwards. Null when a file is not in the browser's cache, or was closed for a delete.</summary>
        public async Task<Uint8Array?> ReadRangesAsync(long[] offsets, int[] counts, CancellationToken cancellationToken = default)
        {
            return Group is { } group ? await group.ReadRangesAsync(offsets, counts, cancellationToken).ConfigureAwait(false) : null;
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing && _group != null) _ = _group.CloseAsync();
            base.Dispose(disposing);
        }

        public bool CanReadSync => Parts.All(p => ((IJSReadStream)p).CanReadSync);

        public async Task<Uint8Array> ReadUint8ArrayAsync(int count, CancellationToken cancellationToken = default)
        {
            var (s, n) = Here(count);
            if (n == 0) return new Uint8Array(0);
            var a = await ((IJSReadStream)s).ReadUint8ArrayAsync(n, cancellationToken).ConfigureAwait(false);
            Pos += a.Length;
            return a;
        }

        public Uint8Array ReadUint8Array(int count)
        {
            var (s, n) = Here(count);
            if (n == 0) return new Uint8Array(0);
            var a = ((IJSReadStream)s).ReadUint8Array(n);
            Pos += a.Length;
            return a;
        }
    }
}

/// <summary>
/// One tensor of a GGUF model as a stream of its raw file bytes: position 0 is its first byte, the length its size
/// (<see cref="GGUFModel.OpenTensorStream"/>). It keeps its own position and does not own the model's source. Over files,
/// streams of different tensors may be read at the same time; over any other source they share the source's position, so
/// one read at a time. JS-backed when the source is.
/// </summary>
internal class GGUFTensorStream : Stream
{
    private readonly GGUFModel _model;
    private protected readonly long Start;
    private protected long Pos;
    private readonly long _length;

    private protected GGUFTensorStream(GGUFModel model, long start, long length) { _model = model; Start = start; _length = length; }

    public static GGUFTensorStream Create(GGUFModel model, long start, long length)
        => model.SourceStream is IJSReadStream js ? new JSGGUFTensorStream(model, js, start, length) : new GGUFTensorStream(model, start, length);

    private protected int Cap(int count) => (int)Math.Min(count, Math.Max(0, _length - Pos));

    public override bool CanRead => true;
    public override bool CanSeek => true;
    public override bool CanWrite => false;
    public override long Length => _length;
    public override long Position { get => Pos; set => Seek(value, SeekOrigin.Begin); }
    public override long Seek(long offset, SeekOrigin origin)
    {
        long p = origin switch { SeekOrigin.Begin => offset, SeekOrigin.Current => Pos + offset, _ => _length + offset };
        if (p < 0) throw new IOException("seek before the start of the stream");
        return Pos = p;
    }
    public override int Read(Span<byte> buffer)
    {
        int n = Cap(buffer.Length);
        if (n > 0) { _model.ReadSource(Start + Pos, buffer[..n]); Pos += n; }
        return n;
    }
    public override int Read(byte[] buffer, int offset, int count) => Read(buffer.AsSpan(offset, count));
    public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
    {
        int n = Cap(buffer.Length);
        if (n > 0) { await _model.ReadSourceAsync(Start + Pos, buffer[..n], cancellationToken).ConfigureAwait(false); Pos += n; }
        return n;
    }
    public override Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken cancellationToken)
        => ReadAsync(buffer.AsMemory(offset, count), cancellationToken).AsTask();
    public override void Flush() { }
    public override void SetLength(long value) => throw new NotSupportedException();
    public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();

    private sealed class JSGGUFTensorStream(GGUFModel model, IJSReadStream js, long start, long length) : GGUFTensorStream(model, start, length), IJSReadStream
    {
        public bool CanReadSync => js.CanReadSync;
        public async Task<Uint8Array> ReadUint8ArrayAsync(int count, CancellationToken cancellationToken = default)
        {
            int n = Cap(count);
            if (n == 0) return new Uint8Array(0);
            ((Stream)js).Position = Start + Pos;
            var a = await js.ReadUint8ArrayAsync(n, cancellationToken).ConfigureAwait(false);
            Pos += a.Length;
            return a;
        }
        public Uint8Array ReadUint8Array(int count)
        {
            int n = Cap(count);
            if (n == 0) return new Uint8Array(0);
            ((Stream)js).Position = Start + Pos;
            var a = js.ReadUint8Array(n);
            Pos += a.Length;
            return a;
        }
    }
}
