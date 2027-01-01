using System.Collections;
using System.Text;

namespace SpawnDev.ILGPU.ML.GGUF;

/// <summary>
/// A list of texts of a GGUF header that stays as the file has it, and is decoded by whoever reads it: the value of <c>tokenizer.ggml.merges</c> in <see cref="GGUFModel.Metadata"/>. Gemma 4 has 514,906 of them,
/// needed for one table of the tokenizer and never again. <see cref="GGUFModel.GetMetadataStringArray"/> gives them as strings.
/// </summary>
public sealed class GGUFStringList : IReadOnlyList<string>
{
    private readonly byte[] _data;      // of each text its length in 8 bytes, then the text
    private string[]? _decoded;

    internal GGUFStringList(byte[] data, int count) { _data = data; Count = count; }

    /// <summary>How many texts there are.</summary>
    public int Count { get; }

    /// <summary>The bytes (UTF-8) of the text at <paramref name="at"/>, which moves to the next one.</summary>
    internal ReadOnlySpan<byte> Next(ref int at)
    {
        int length = (int)BitConverter.ToUInt64(_data, at); var text = _data.AsSpan(at + 8, length); at += 8 + length; return text;
    }

    /// <summary>All of them as strings, decoded at the first call.</summary>
    public string[] ToArray()
    {
        if (_decoded is { } known) return known;
        var all = new string[Count]; int at = 0; for (int i = 0; i < all.Length; i++) all[i] = Encoding.UTF8.GetString(Next(ref at));
        return _decoded = all;
    }

    /// <inheritdoc/>
    public string this[int index] => ToArray()[index];
    /// <inheritdoc/>
    public IEnumerator<string> GetEnumerator() => ((IEnumerable<string>)ToArray()).GetEnumerator();
    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
    /// <inheritdoc/>
    public override string ToString() => $"{Count} texts";
}
