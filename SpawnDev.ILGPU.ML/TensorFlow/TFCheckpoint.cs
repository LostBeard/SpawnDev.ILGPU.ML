using System.Buffers.Binary;
using System.Numerics;
using System.Text;
using SpawnDev.ILGPU.ML.Onnx;

namespace SpawnDev.ILGPU.ML.TensorFlow;

/// <summary>Where a checkpoint keeps one value.</summary>
public sealed class TFCheckpointEntry
{
    /// <summary>A TensorFlow <c>DataType</c>.</summary>
    public int DataType { get; init; }
    public int[] Shape { get; init; } = Array.Empty<int>();

    /// <summary>Which data file, and the place in it.</summary>
    public int Shard { get; init; }
    public long Offset { get; init; }
    public long Size { get; init; }

    /// <summary>The value was saved in several pieces, which lie in different places.</summary>
    public bool Partitioned => Pieces != null;
    internal uint Crc { get; init; }

    /// <summary>The pieces and where they begin in this value. A piece can begin before it and end behind it, when this is itself a part of what was saved.</summary>
    internal (int[] Start, TFCheckpointEntry Piece)[]? Pieces { get; init; }

    /// <summary>The bytes of a value in pieces. <paramref name="read"/> gives those of a piece.</summary>
    internal async Task<byte[]> Together(Func<TFCheckpointEntry, Task<byte[]>> read)
    {
        int rank = Shape.Length, one = TFTensor.BytesOf(DataType); var all = new byte[checked((int)Size)]; long covered = 0;
        foreach (var (start, piece) in Pieces!)
        {
            var from = start.Select(s => Math.Max(0, s)).ToArray(); var count = from.Select((f, d) => (int)Math.Min(Shape[d], (long)start[d] + piece.Shape[d]) - f).ToArray(); if (count.Any(n => n <= 0)) continue;
            var bytes = await read(piece).ConfigureAwait(false); long rows = 1; foreach (int n in count.AsSpan(0, rank - 1).ToArray()) rows *= n; int row = count[^1] * one; covered += rows * count[^1];
            for (long k = 0; k < rows; k++)
            {
                long rest = k, here = 0, there = 0, step = 1, over = 1;                    // row k of the common box, in this value and in the piece
                for (int d = rank - 1; d >= 0; d--) { long at = d == rank - 1 ? 0 : rest % count[d]; if (d < rank - 1) rest /= count[d]; here += (from[d] + at) * step; there += (from[d] + at - start[d]) * over; step *= Shape[d]; over *= piece.Shape[d]; }
                bytes.AsSpan((int)(there * one), row).CopyTo(all.AsSpan((int)(here * one)));
            }
        }
        if (covered * one != Size) throw new InvalidDataException($"TensorFlow checkpoint: the pieces of a value of ({string.Join(",", Shape)}) have {covered:N0} numbers together"); return all;
    }
}

/// <summary>
/// The index of a TensorFlow checkpoint: <c>name.index</c> lists the values, <c>name.data-00000-of-00001</c> and on hold their bytes one after the other.
/// <para>The index is a sorted table in LevelDB's format (tensorflow/core/util/tensor_bundle, tsl/lib/io/table): blocks of entries whose keys leave out what they share with the one before, a block that lists the blocks, and a footer.</para>
/// </summary>
public sealed class TFCheckpoint
{
    /// <summary>The values by their keys: a variable's name in TensorFlow 1, a path through the model's objects in TensorFlow 2.</summary>
    public Dictionary<string, TFCheckpointEntry> Entries { get; } = new(StringComparer.Ordinal);

    /// <summary>The number of data files.</summary>
    public int Shards { get; private set; } = 1;

    /// <summary>The name of a data file. <paramref name="front"/> is the index's name without <c>.index</c>.</summary>
    public string DataFile(string front, int shard) => FormattableString.Invariant($"{front}.data-{shard:00000}-of-{Shards:00000}");

    private const ulong Magic = 0xdb4775248b80fb57; private const int Footer = 48;

    /// <summary>Reads the index file.</summary>
    public static TFCheckpoint Parse(byte[] index)
    {
        if (index.Length < Footer || BinaryPrimitives.ReadUInt64LittleEndian(index.AsSpan(index.Length - 8)) != Magic) throw new InvalidDataException("TensorFlow checkpoint: this is no index file");
        var checkpoint = new TFCheckpoint(); long names = (64L << 20) + 16L * index.Length;                     // a key takes over what it shares with the one before, so a small file could write names without end
        int at = index.Length - Footer; Handle(index, ref at); var (offset, size) = Handle(index, ref at);
        long read = 0;                                                                                        // a table lists its blocks as they lie in the file: each is read once
        foreach (var (_, block) in Read(index, offset, size, ref names))
        {
            int place = 0; var (from, length) = Handle(block, ref place);
            if (from < read) throw new InvalidDataException("TensorFlow checkpoint: the index lists its blocks more than once, or not as they lie in the file");
            foreach (var (key, value) in Read(index, from, length, ref names)) checkpoint.Add(key, value);
            read = from + length;
        }
        checkpoint.FindPieces();
        foreach (var (key, entry) in checkpoint.Entries.Concat(checkpoint._pieces)) if (entry.Shard < 0 || entry.Shard >= checkpoint.Shards) throw new InvalidDataException($"TensorFlow checkpoint: '{key}' is in data file {entry.Shard} of {checkpoint.Shards}");
        return checkpoint;
    }

    private void Add(byte[] key, byte[] value)
    {
        var reader = new ProtobufReader(value);
        if (key.Length == 0)           // BundleHeaderProto { num_shards = 1, endianness = 2 }
        {
            while (reader.HasMore)
            {
                var (field, wire) = reader.ReadTag();
                if (field == 1 && wire == 0) Shards = reader.ReadInt32(); else if (field == 2 && wire == 0) { if (reader.ReadVarint() != 0) throw new NotSupportedException("TensorFlow checkpoint: written on a machine that stores the largest byte of a number first"); } else reader.SkipField(wire);
            }
            if (Shards is < 1 or > 99999) throw new InvalidDataException($"TensorFlow checkpoint: {Shards} data files"); return;
        }
        int type = 0, shard = 0; int[] shape = Array.Empty<int>(); long offset = 0, size = 0; uint crc = 0; List<byte[]>? pieces = null;           // BundleEntryProto { dtype = 1, shape = 2, shard_id = 3, offset = 4, size = 5, crc32c = 6, slices = 7 }
        while (reader.HasMore)
        {
            var (field, wire) = reader.ReadTag();
            switch (field, wire)
            {
                case (1, 0): type = reader.ReadInt32(); break;
                case (2, 2): { var s = reader.ReadSubMessage(); shape = TFGraphDefParser.ParseShape(ref s) ?? throw new InvalidDataException("TensorFlow checkpoint: a value without a shape"); break; }
                case (3, 0): shard = reader.ReadInt32(); break;
                case (4, 0): offset = reader.ReadInt64(); break;
                case (5, 0): size = reader.ReadInt64(); break;
                case (6, 5): crc = reader.ReadFixed32(); break;
                case (7, 2): { var (from, length) = reader.ReadBytesReference(); (pieces ??= new()).Add(value.AsSpan(from, length).ToArray()); break; }
                default: reader.SkipField(wire); break;
            }
        }
        bool piece = key[0] == 0; string name = piece ? Encoding.Latin1.GetString(key) : Encoding.UTF8.GetString(key);                       // the key of a piece is no text: a value's name and a place
        int bytes = TFTensor.BytesOf(type); long count = 1; foreach (int d in shape) if (d < 0 || (count *= d) > int.MaxValue) throw new InvalidDataException($"TensorFlow checkpoint: '{name}' has the shape ({string.Join(",", shape)})");
        if (offset < 0 || size < 0 || bytes > 0 && pieces == null && size != count * bytes) throw new InvalidDataException($"TensorFlow checkpoint: '{name}' of ({string.Join(",", shape)}) has {size} bytes at {offset}");
        (piece ? _pieces : Entries)[name] = new TFCheckpointEntry { DataType = type, Shape = shape, Shard = shard, Offset = offset, Size = size, Crc = crc }; if (pieces != null && !piece) _cut[name] = (key, pieces);
    }

    // ── Values in pieces ──

    private readonly Dictionary<string, TFCheckpointEntry> _pieces = new(StringComparer.Ordinal); private readonly Dictionary<string, (byte[] Key, List<byte[]> Slices)> _cut = new(StringComparer.Ordinal);

    private void FindPieces()
    {
        foreach (var (name, (key, slices)) in _cut)
        {
            var whole = Entries[name]; int rank = whole.Shape.Length, one = TFTensor.BytesOf(whole.DataType); if (rank == 0 || one == 0) throw new InvalidDataException($"TensorFlow checkpoint: '{name}' of ({string.Join(",", whole.Shape)}) in pieces"); var found = new (int[], TFCheckpointEntry)[slices.Count];
            for (int k = 0; k < found.Length; k++)
            {
                var (start, length) = Slice(slices[k], whole.Shape, name); if (!_pieces.TryGetValue(Encoding.Latin1.GetString(PieceKey(key, slices[k])), out var piece)) throw new InvalidDataException($"TensorFlow checkpoint: '{name}' has a piece at ({string.Join(",", start)}) that the index does not list");
                if (piece.DataType != whole.DataType || !piece.Shape.SequenceEqual(length)) throw new InvalidDataException($"TensorFlow checkpoint: the piece of '{name}' at ({string.Join(",", start)}) has the shape ({string.Join(",", piece.Shape)})"); found[k] = (start, piece);
            }
            Entries[name] = Joined(whole.DataType, whole.Shape, found);
        }
        _cut.Clear();
    }

    private static TFCheckpointEntry Joined(int type, int[] shape, (int[] Start, TFCheckpointEntry Piece)[] pieces)
    {
        if (pieces.Length == 0) throw new InvalidDataException($"TensorFlow checkpoint: a value of ({string.Join(",", shape)}) of which nothing was saved"); if (pieces.Length == 1 && pieces[0].Start.All(s => s == 0) && pieces[0].Piece.Shape.SequenceEqual(shape)) return pieces[0].Piece;
        return new TFCheckpointEntry { DataType = type, Shape = shape, Shard = pieces[0].Piece.Shard, Offset = pieces[0].Piece.Offset, Size = shape.Aggregate((long)TFTensor.BytesOf(type), (a, d) => a * d), Pieces = pieces };
    }

    /// <summary>A part of a value, as the restoring node writes it: <c>6 5 0,2:-</c> = of a value of (6, 5) two rows from row 0 on, and all columns.</summary>
    internal TFCheckpointEntry Part(string name, string part)
    {
        var whole = Entries[name]; if (part.Length == 0) return whole; int rank = whole.Shape.Length; var words = part.Split(' '); var sides = words[^1].Split(':'); int[] start = new int[rank], length = (int[])whole.Shape.Clone();
        bool good = rank > 0 && words.Length == rank + 1 && sides.Length == rank; for (int d = 0; good && d < rank; d++) if (sides[d] != "-") good = sides[d].Split(',') is [var a, var b] && int.TryParse(a, out start[d]) && int.TryParse(b, out length[d]) && start[d] >= 0 && length[d] > 0 && start[d] <= whole.Shape[d] - length[d];
        if (!good) throw new InvalidDataException($"TensorFlow checkpoint: the part '{part}' of '{name}' ({string.Join(",", whole.Shape)})"); var from = whole.Pieces ?? new[] { (new int[rank], whole) };
        return Joined(whole.DataType, length, from.Where(p => p.Start.Zip(p.Piece.Shape).Select((s, d) => s.First < start[d] + length[d] && s.First + s.Second > start[d]).All(v => v)).Select(p => (p.Start.Select((s, d) => s - start[d]).ToArray(), p.Piece)).ToArray());
    }

    /// <summary>TensorSliceProto { extent = 1 { start = 1, length = 2 } }: a side without a length is whole.</summary>
    private static (int[] Start, int[] Length) Slice(byte[] slice, int[] shape, string name)
    {
        var sides = Sides(slice); if (sides.Count != shape.Length) throw new InvalidDataException($"TensorFlow checkpoint: '{name}' of ({string.Join(",", shape)}) has a piece with {sides.Count} sides"); int[] start = new int[shape.Length], length = (int[])shape.Clone();
        for (int d = 0; d < shape.Length; d++) if (sides[d].Length >= 0) { if (sides[d].Start < 0 || sides[d].Length > shape[d] || sides[d].Start > shape[d] - sides[d].Length) throw new InvalidDataException($"TensorFlow checkpoint: '{name}' of ({string.Join(",", shape)}) has a piece from {sides[d].Start} on with {sides[d].Length}"); (start[d], length[d]) = ((int)sides[d].Start, (int)sides[d].Length); }
        return (start, length);
    }

    private static List<(long Start, long Length)> Sides(byte[] slice)
    {
        var sides = new List<(long, long)>(); var reader = new ProtobufReader(slice);
        while (reader.HasMore)
        {
            var (field, wire) = reader.ReadTag(); if (field != 1 || wire != 2) { reader.SkipField(wire); continue; } long start = 0, length = -1; var side = reader.ReadSubMessage();
            while (side.HasMore) { var (f, w) = side.ReadTag(); if (f == 1 && w == 0) start = side.ReadInt64(); else if (f == 2 && w == 0) length = Math.Max(0, side.ReadInt64()); else side.SkipField(w); }
            sides.Add((start, length));
        }
        return sides;
    }

    /// <summary>The key of a piece (EncodeTensorNameSlice in tensorflow/core/util/saved_tensor_slice_util.cc): 0, the name, the number of sides, and of each side the start and the length, in a form that sorts as the numbers do (tsl/lib/strings/ordered_code.cc).</summary>
    private static byte[] PieceKey(byte[] name, byte[] slice)
    {
        var key = new List<byte> { 0 }; void Count(ulong n) { int bytes = 0; for (ulong v = n; v > 0; v >>= 8) bytes++; key.Add((byte)bytes); for (int k = bytes - 1; k >= 0; k--) key.Add((byte)(n >> 8 * k)); }
        void Signed(long n)            // as many bytes as it has groups of seven bits; the first bits say how many
        {
            int length = (64 - BitOperations.LeadingZeroCount((ulong)(n < 0 ? ~n : n))) / 7 + 1; var bytes = new byte[10]; if (n < 0) bytes[0] = bytes[1] = 0xFF; BinaryPrimitives.WriteInt64BigEndian(bytes.AsSpan(2), n); int at = 10 - length;
            if (length < 9) bytes[at] ^= (byte)(0xFF00 >> length); else { bytes[at] ^= 0xFF; bytes[at + 1] ^= (byte)(length == 9 ? 0x80 : 0xC0); } key.AddRange(bytes.AsSpan(at).ToArray());
        }
        foreach (byte b in name) { key.Add(b); if (b == 0) key.Add(0xFF); else if (b == 0xFF) key.Add(0); } key.Add(0); key.Add(1);
        var sides = Sides(slice); Count((ulong)sides.Count); foreach (var (start, length) in sides) { Signed(start); Signed(length); } return key.ToArray();
    }

    // ── The table ──

    private static ulong Number(ReadOnlySpan<byte> data, ref int at)
    {
        ulong value = 0;
        for (int shift = 0; shift < 64 && at < data.Length; shift += 7) { byte b = data[at++]; value |= (ulong)(b & 0x7F) << shift; if (b < 0x80) return value; }
        throw new InvalidDataException("TensorFlow checkpoint: a number in the index has no end");
    }

    private static (long Offset, long Size) Handle(ReadOnlySpan<byte> data, ref int at) => ((long)Number(data, ref at), (long)Number(data, ref at));

    /// <summary>The entries of a block: how much of the key is that of the one before, the rest of the key, the value. The places where keys begin anew stand behind them.</summary>
    private static List<(byte[] Key, byte[] Value)> Read(byte[] file, long offset, long size, ref long names)
    {
        if (offset < 0 || size < 4 || offset > file.Length || size > file.Length - offset - 5) throw new InvalidDataException("TensorFlow checkpoint: the index ends before one of its blocks does");
        var whole = file.AsSpan((int)offset, (int)size + 5); int kind = whole[(int)size]; if (kind != 0) throw new NotSupportedException("TensorFlow checkpoint: a compressed index, which TensorFlow does not write");
        if (Crc(whole[..((int)size + 1)]) != BinaryPrimitives.ReadUInt32LittleEndian(whole[((int)size + 1)..])) throw new InvalidDataException("TensorFlow checkpoint: the index is damaged");
        var block = whole[..(int)size]; long starts = BinaryPrimitives.ReadUInt32LittleEndian(block[^4..]), end = size - 4 - 4 * starts; if (end < 0) throw new InvalidDataException("TensorFlow checkpoint: a block of the index is too short");
        var entries = new List<(byte[], byte[])>(); var data = block[..(int)end]; byte[] last = Array.Empty<byte>();
        for (int at = 0; at < data.Length;)
        {
            ulong shared = Number(data, ref at), rest = Number(data, ref at), length = Number(data, ref at);
            if (shared > (ulong)last.Length || rest > (ulong)(data.Length - at) || length > (ulong)(data.Length - at) - rest) throw new InvalidDataException("TensorFlow checkpoint: an entry of the index is longer than its block");
            var key = new byte[shared + rest]; if ((names -= key.Length) < 0) throw new InvalidDataException("TensorFlow checkpoint: the names in the index are longer than any model's"); last.AsSpan(0, (int)shared).CopyTo(key); data.Slice(at, (int)rest).CopyTo(key.AsSpan((int)shared)); at += (int)rest;
            entries.Add((key, data.Slice(at, (int)length).ToArray())); at += (int)length; last = key;
        }
        return entries;
    }

    /// <summary>The checksum as TensorFlow stores it: CRC-32C, turned and moved, so that a checksum of data with checksums in it stays a good one.</summary>
    internal static uint Crc(ReadOnlySpan<byte> data)
    {
        uint crc = uint.MaxValue; int at = 0;
        for (; at + 8 <= data.Length; at += 8) crc = BitOperations.Crc32C(crc, BinaryPrimitives.ReadUInt64LittleEndian(data[at..]));
        for (; at < data.Length; at++) crc = BitOperations.Crc32C(crc, data[at]);
        crc = ~crc; return ((crc >> 15) | (crc << 17)) + 0xa282ead8u;
    }
}
