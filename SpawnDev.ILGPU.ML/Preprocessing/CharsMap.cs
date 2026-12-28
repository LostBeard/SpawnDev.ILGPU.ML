using System.Buffers.Binary;
using System.Text;

namespace SpawnDev.ILGPU.ML.Preprocessing;

/// <summary>
/// The table of character replacements of a SentencePiece model (NormalizerSpec.precompiled_charsmap; GGUF <c>tokenizer.ggml.precompiled_charsmap</c>): what NFKC and a few rules more make of a text before it is cut into pieces. XLM-RoBERTa's
/// (bge-m3 and its rerankers) turns every kind of white space into a space, full-width letters into plain ones and ligatures into their letters.
/// <para>The layout: the byte size of a double array, the array, then the replacements, each closed by a zero. A node is 32 bits: bits 0-7 the byte that leads to it (bit 31 is set in a value), bit 8 says that a value stands behind it, bit 9 and
/// bits 10-30 are the offset to its children. From the parent a byte leads to parent ^ offset ^ byte (S. Kanda: Space- and Time-Efficient String Dictionaries, 2018; Darts-clone).</para>
/// </summary>
internal sealed class CharsMap
{
    private readonly uint[] _nodes; private readonly byte[] _to;

    internal CharsMap(ReadOnlySpan<byte> table)
    {
        if (table.Length < 4) throw new InvalidDataException("the table of character replacements is cut off");
        uint size = BinaryPrimitives.ReadUInt32LittleEndian(table);
        if (size == 0 || size % 4 != 0 || size > (uint)(table.Length - 4)) throw new InvalidDataException($"a table of character replacements of {size} bytes in {table.Length}");
        _nodes = new uint[size / 4]; for (int i = 0; i < _nodes.Length; i++) _nodes[i] = BinaryPrimitives.ReadUInt32LittleEndian(table.Slice(4 + 4 * i));
        _to = table[(4 + (int)size)..].ToArray();
        if (_to.Length > 0 && _to[^1] != 0) throw new InvalidDataException("the last character replacement has no end");
    }

    /// <summary>The longest beginning of <paramref name="text"/> that has a replacement: how many bytes it has (0: none) and what takes their place.</summary>
    internal int Match(ReadOnlySpan<byte> text, out ReadOnlySpan<byte> to)
    {
        int length = 0, at = 0; uint node = Offset(Node(0));
        for (int i = 0; i < text.Length && text[i] != 0; i++)
        {
            node ^= text[i]; uint n = Node(node); if ((n & 0x800000FF) != text[i]) break;
            node ^= Offset(n); if ((n >> 8 & 1) != 0) { length = i + 1; at = (int)(Node(node) & 0x7FFFFFFF); }
        }
        to = default; if (length == 0) return 0;
        if (at >= _to.Length) throw new InvalidDataException("a character replacement lies outside its table");
        to = _to.AsSpan(at); to = to[..to.IndexOf((byte)0)]; return length;
    }

    /// <summary>The whole text with every match replaced.</summary>
    internal string Apply(string text)
    {
        byte[] b = Encoding.UTF8.GetBytes(text); var o = new MemoryStream(b.Length + 16);
        for (int i = 0; i < b.Length;)
        {
            int n = Match(b.AsSpan(i), out var to);
            if (n > 0) o.Write(to); else { n = Math.Min(b.Length - i, b[i] < 0x80 ? 1 : b[i] < 0xE0 ? 2 : b[i] < 0xF0 ? 3 : 4); o.Write(b, i, n); }
            i += n;
        }
        return Encoding.UTF8.GetString(o.GetBuffer(), 0, (int)o.Length);
    }

    private uint Node(uint i) => i < (uint)_nodes.Length ? _nodes[i] : throw new InvalidDataException("the table of character replacements points outside itself");
    private static uint Offset(uint node) => node >> 10 << (int)((node & 1u << 9) >> 6);
}
