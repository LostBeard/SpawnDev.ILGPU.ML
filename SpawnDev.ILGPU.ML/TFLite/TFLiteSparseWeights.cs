using SpawnDev.ILGPU.ML.Graph;
namespace SpawnDev.ILGPU.ML.TFLite;

/// <summary>
/// Weights of which the file has only those that are not zero. Their dimensions (the tensor's own, then those of a block, if the values stand in blocks) come in an order of the file's choosing. A dense dimension has all its places; of
/// a sparse one the file lists the places that hold anything, for each place of the dimensions before it. The values follow in that order.
/// </summary>
internal static class TFLiteSparseWeights
{
    /// <summary>A tensor may be so many times larger than what the file has of it, beyond <see cref="Free"/> values: a few bytes must not ask for all the memory.</summary>
    private const long MostGrowth = 4096, Free = 1 << 20;

    private sealed record Level(int Size, int[]? Segments, int[]? Places);

    /// <summary>All the bytes of the tensor, with the zeros. <paramref name="stored"/> are those in the file.</summary>
    internal static byte[] Dense(FlatBufferReader file, TFLiteTensor tensor, byte[] stored, int offset, int length)
    {
        InvalidDataException Wrong(string what) => new($"TFLite: the sparse tensor '{tensor.Name}' of ({string.Join(",", tensor.Shape)}): {what}");
        int[] shape = tensor.Shape; int rank = shape.Length, wide = (int)(TFLiteModel.BytesOf(tensor.Type, 8) / 8); if (wide == 0) throw new NotSupportedException($"TFLite: '{tensor.Name}' is sparse with values of the type {tensor.Type}");
        int[] Numbers(int vector) { var list = new int[file.VectorLength(vector)]; for (int i = 0; i < list.Length; i++) list[i] = file.VectorInt32(vector, i); return list; }
        if (rank == 0) throw Wrong("a single number"); int[] order = Numbers(file.ReadFieldOffset(tensor.SparsityOffset, 0)), blocks = Numbers(file.ReadFieldOffset(tensor.SparsityOffset, 1)); int levels = rank + blocks.Length, table = file.ReadFieldOffset(tensor.SparsityOffset, 2);
        if (order.Length != levels || file.VectorLength(table) != levels || levels > 2 * NodeWriter.MostSides) throw Wrong("dimensions that do not fit");
        if (!order.Take(rank).Order().SequenceEqual(Enumerable.Range(0, rank)) || !order.Skip(rank).Order().SequenceEqual(Enumerable.Range(rank, blocks.Length)) || blocks.Any(d => d < 0 || d >= rank) || blocks.Distinct().Count() != blocks.Length) throw Wrong("an order that names a dimension twice");

        int[] List(int level, int field)        // the numbers have 4, 2 or 1 bytes
        {
            int kind = file.ReadFieldByte(level, field), holder = file.ReadFieldOffset(level, field + 1), at = holder == 0 ? 0 : file.ReadFieldOffset(holder, 0), n = file.VectorLength(at); if (kind is not (1 or 2 or 3)) throw Wrong("a list of an unknown kind");
            if (n * (kind == 1 ? 4L : kind == 2 ? 2 : 1) > file.Length - 4L - at) throw Wrong("a list that goes on behind the end of the file");
            var list = new int[n]; for (int i = 0; i < n; i++) list[i] = kind == 1 ? file.VectorInt32(at, i) : kind == 2 ? file.ReadUInt16(at + 4 + 2 * i) : file.ReadByte(at + 4 + i); return list;
        }
        var level = new Level[levels];
        for (int l = 0; l < levels; l++) { int t = file.VectorTableElement(table, l); level[l] = file.ReadFieldByte(t, 0) == 0 ? new(file.ReadFieldInt32(t, 1), null, null) : new(0, List(t, 2), List(t, 4)); }

        // how large the blocks are, and what of a dimension is left for the blocks' own places
        var block = new int[blocks.Length]; var size = (int[])shape.Clone();
        for (int l = rank; l < levels; l++) { if (level[l].Segments != null || level[l].Size < 1) throw Wrong("a block that is sparse itself"); block[order[l] - rank] = level[l].Size; }
        for (int b = 0; b < block.Length; b++) { if (shape[blocks[b]] % block[b] != 0) throw Wrong($"blocks of {block[b]}"); size[blocks[b]] /= block[b]; }
        long all = 1; foreach (int d in shape) all = Math.Min(all * d, long.MaxValue >> 32); if (all * wide > int.MaxValue || all > Free && all / MostGrowth > length / wide) throw Wrong($"{length / wide} values for all of it");
        long steps = 0, most = (levels + 1L) * all + Free; int next = 0; var dense = new byte[all * wide]; var step = new int[rank]; step[rank - 1] = 1; for (int d = rank - 2; d >= 0; d--) step[d] = step[d + 1] * shape[d + 1];

        // the places of a level stand `apart` in the tensor: a dimension's own ones a block apart, those in a block next to each other
        var apart = new int[levels]; var places = new int[levels];
        for (int l = 0; l < levels; l++) { int d = order[l] < rank ? order[l] : blocks[order[l] - rank], b = order[l] < rank ? Array.IndexOf(blocks, d) : -1; apart[l] = step[d] * (b >= 0 ? block[b] : 1); places[l] = order[l] < rank ? size[d] : block[order[l] - rank]; }
        void Fill(int l, int before, int at)
        {
            if (++steps > most) throw Wrong("more places than it has");
            if (l == levels)
            {
                if ((next + 1L) * wide > length) throw Wrong($"only {length / wide} values"); for (int b = 0; b < wide; b++) dense[at * wide + b] = stored[offset + next * wide + b]; next++; return;
            }
            var (count, segments, holds) = level[l];
            if (segments == null) { if (count != places[l]) throw Wrong($"{count} places for {places[l]}"); for (int i = 0; i < count; i++) Fill(l + 1, before * count + i, at + i * apart[l]); return; }
            if (before < 0 || before + 1 >= segments.Length || segments[before] < 0 || segments[before + 1] > holds!.Length) throw Wrong("a list that ends too early");
            for (int i = segments[before]; i < segments[before + 1]; i++) { int place = holds[i]; if (place < 0 || place >= places[l]) throw Wrong($"place {place} of {places[l]}"); Fill(l + 1, i, at + place * apart[l]); }
        }
        Fill(0, 0, 0); return dense;
    }
}
