using System.Numerics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>The rows of a K/V store that <see cref="PrefixFile"/> keeps: several arrays on the device, each with one row a token, rows of one array of one size.</summary>
internal interface IPrefixRows
{
    /// <summary>What a value is ("F16", "BF16", "F32"): rows of another kind are not taken.</summary>
    string ValueType { get; }
    /// <summary>Bytes of a row, by array.</summary>
    int[] RowBytes { get; }
    Task ReadAsync(int array, int row, Memory<byte> into);
    void Write(int array, int row, ReadOnlySpan<byte> from);
}

/// <summary>A state beside the K/V rows (a recurrent model's), which holds for the end of the prefix only. <paramref name="What"/>: six numbers that say which one and how large.</summary>
internal sealed record PrefixState(int[] What, ArrayView1D<float, Stride1D.Dense> View);

/// <summary>
/// The beginning of a context in a file: its tokens, their K/V rows and the model's states behind them, so that a program which starts again does not read a long system text again. In it: a mark, the model and the kind of the store
/// (nothing else takes the rows), the tokens, what states there are, a checksum of these; the rows array by array, the states, and a checksum over all of it.
/// </summary>
internal static class PrefixFile
{
    private const string Mark = "SpawnDev K/V prefix 2";     // the number changes with the layout of the file or of the stores
    private const int Part = 8 << 20;

    internal static async Task ReadAsync<T>(ArrayView1D<T, Stride1D.Dense> store, long at, Memory<byte> into) where T : unmanaged
        => MemoryMarshal.AsBytes((await store.SubView(at, into.Length / System.Runtime.CompilerServices.Unsafe.SizeOf<T>()).CopyToHostAsync().ConfigureAwait(false)).AsSpan()).CopyTo(into.Span);

    internal static void Write<T>(ArrayView1D<T, Stride1D.Dense> store, long at, ReadOnlySpan<byte> from) where T : unmanaged
    {
        var values = MemoryMarshal.Cast<byte, T>(from).ToArray(); store.SubView(at, values.Length).CopyFromCPU(values);
    }

    public static async Task SaveAsync(Stream to, string model, IPrefixRows rows, int[] tokens, bool drafts, IReadOnlyList<PrefixState> states, CancellationToken ct)
    {
        var head = new MemoryStream();
        using (var w = new BinaryWriter(head, Encoding.UTF8, leaveOpen: true))
        {
            w.Write(Mark); w.Write(model); w.Write(drafts); w.Write(rows.ValueType); w.Write(rows.RowBytes.Length); foreach (int bytes in rows.RowBytes) w.Write(bytes);
            w.Write(states.Count); foreach (var s in states) { foreach (int number in s.What) w.Write(number); w.Write((int)s.View.Length); }
            w.Write(tokens.Length); foreach (int id in tokens) w.Write(id);
        }
        var sum = new Checksum(); var first = head.ToArray(); sum.Add(first);
        var size = new byte[4]; BitConverter.TryWriteBytes(size, first.Length); await to.WriteAsync(size, ct).ConfigureAwait(false); await to.WriteAsync(first, ct).ConfigureAwait(false); await EndAsync().ConfigureAwait(false);
        foreach (var (array, row, count, bytes) in Parts(rows, tokens.Length))
        {
            ct.ThrowIfCancellationRequested();
            var part = new byte[count * bytes]; await rows.ReadAsync(array, row, part).ConfigureAwait(false);
            sum.Add(part); await to.WriteAsync(part, ct).ConfigureAwait(false);
        }
        foreach (var s in states)
        {
            ct.ThrowIfCancellationRequested();
            var part = new byte[s.View.Length * 4]; await ReadAsync(s.View, 0, part).ConfigureAwait(false);
            sum.Add(part); await to.WriteAsync(part, ct).ConfigureAwait(false);
        }
        await EndAsync().ConfigureAwait(false);
        async Task EndAsync() { var end = new byte[8]; BitConverter.TryWriteBytes(end, sum.Value); await to.WriteAsync(end, ct).ConfigureAwait(false); }
    }

    /// <summary>
    /// Puts the rows of a file on the device, at most <paramref name="most"/> of them (all or none when there are states), and returns their tokens and whether the draft block's are among them. Null, with nothing changed, for a file
    /// of another model or store. <paramref name="rowsFor"/>: the store, with the draft block's rows or without (null: there is none). <paramref name="begins"/> is called with the number of rows before the first one is written over: from there on the store
    /// holds nothing of before. <paramref name="stateFor"/>: where a state goes. Throws <see cref="InvalidDataException"/> for a file that is damaged, cut off or none of these.
    /// </summary>
    public static async Task<(int[] Tokens, bool Drafts)?> LoadAsync(Stream from, string model, Func<bool, IPrefixRows?> rowsFor, int most, Func<int, Task> begins, Func<int[], ArrayView1D<float, Stride1D.Dense>> stateFor, CancellationToken ct)
    {
        try
        {
            var size = new byte[4]; await from.ReadExactlyAsync(size, ct).ConfigureAwait(false); int length = BitConverter.ToInt32(size);
            if (length is < 24 or > 1 << 28) throw new InvalidDataException("this is not a saved prefix");
            var first = new byte[length]; await from.ReadExactlyAsync(first, ct).ConfigureAwait(false);
            using var r = new BinaryReader(new MemoryStream(first), Encoding.UTF8);
            string mark = r.ReadString(); if (mark != Mark) { if (mark.StartsWith("SpawnDev K/V prefix", StringComparison.Ordinal)) return null; throw new InvalidDataException("this is not a saved prefix"); }
            var sum = new Checksum(); sum.Add(first); await CheckAsync().ConfigureAwait(false);
            if (r.ReadString() != model) return null;
            bool drafts = r.ReadBoolean(); if (rowsFor(drafts) is not { } rows || r.ReadString() != rows.ValueType || r.ReadInt32() != rows.RowBytes.Length) return null;
            foreach (int bytes in rows.RowBytes) if (r.ReadInt32() != bytes) return null;
            var states = new (int[] What, int Length)[r.ReadInt32()]; for (int i = 0; i < states.Length; i++) { var what = new int[6]; for (int j = 0; j < 6; j++) what[j] = r.ReadInt32(); states[i] = (what, r.ReadInt32()); }
            int count = r.ReadInt32(); if (count < 1 || count != (length - r.BaseStream.Position) / 4) throw new InvalidDataException("the saved prefix is damaged");
            var tokens = new int[count]; for (int i = 0; i < count; i++) tokens[i] = r.ReadInt32();

            int keep = Math.Min(count, most); if (keep < 1 || keep < count && (drafts || states.Length > 0)) return null;
            await begins(keep).ConfigureAwait(false);
            foreach (var (array, row, n, bytes) in Parts(rows, count))
            {
                ct.ThrowIfCancellationRequested();
                var part = new byte[n * bytes]; await from.ReadExactlyAsync(part, ct).ConfigureAwait(false); sum.Add(part);
                int here = Math.Min(n, keep - row); if (here > 0) rows.Write(array, row, part.AsSpan(0, here * bytes));
            }
            foreach (var (what, values) in states)
            {
                ct.ThrowIfCancellationRequested(); var view = stateFor(what); if (view.Length != values) throw new InvalidDataException($"a state of the saved prefix has {values} values, the model's has {view.Length}");
                var part = new byte[values * 4L]; await from.ReadExactlyAsync(part, ct).ConfigureAwait(false); sum.Add(part); Write(view, 0, part);
            }
            await CheckAsync().ConfigureAwait(false);
            return (tokens[..keep], drafts);

            async Task CheckAsync()
            {
                var end = new byte[8]; await from.ReadExactlyAsync(end, ct).ConfigureAwait(false);
                if (BitConverter.ToUInt64(end) != sum.Value) throw new InvalidDataException("the saved prefix is damaged: its checksum is another one");
            }
        }
        catch (EndOfStreamException ex) { throw new InvalidDataException("the saved prefix ends too early", ex); }
    }

    private static IEnumerable<(int Array, int Row, int Count, int Bytes)> Parts(IPrefixRows rows, int tokens)
    {
        for (int a = 0; a < rows.RowBytes.Length; a++)
        {
            int bytes = rows.RowBytes[a], most = Math.Max(1, Part / bytes);
            for (int row = 0; row < tokens; row += most) yield return (a, row, Math.Min(most, tokens - row), bytes);
        }
    }

    /// <summary>
    /// What tells a model from another one: its architecture, name and tensors, and some bytes of the attention matrices of eight blocks and of the last norm (two trainings of one model have the same names and sizes, and other bytes).
    /// Reads from the model's stream, which has to be open still.
    /// </summary>
    public static async Task<string> ModelAsync(GGUFModel model, CancellationToken ct)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var text = new StringBuilder().Append(model.Architecture).Append('|').Append(model.Name).Append('|').Append(model.Passes).Append('\n');
        foreach (var t in model.Tensors) text.Append(t.Name).Append(' ').Append(t.Type).Append(' ').AppendJoin('x', t.Dimensions).Append(' ').Append(t.DataOffset).Append('\n');
        hash.AppendData(Encoding.UTF8.GetBytes(text.ToString()));
        var attention = model.Tensors.Where(t => t.Name.Contains(".attn_", StringComparison.Ordinal) && t.Name.EndsWith(".weight", StringComparison.Ordinal) && t.Dimensions.Length == 2).ToArray();
        var look = Enumerable.Range(0, Math.Min(8, attention.Length)).Select(i => attention[i * (long)attention.Length / Math.Min(8, attention.Length)]).Concat(model.Tensors.Where(t => t.Name == "output_norm.weight"));
        foreach (var t in look)
        {
            await using var bytes = model.OpenTensorStream(t.Name); var some = new byte[(int)Math.Min(4096, bytes.Length)];
            await bytes.ReadExactlyAsync(some, ct).ConfigureAwait(false); hash.AppendData(some);
        }
        return Convert.ToHexString(hash.GetHashAndReset());
    }

    /// <summary>Finds damage, not intent: fast without hardware help, as this runs over hundreds of megabytes in a browser too. The parts have to be added in the sizes they were added in before.</summary>
    private sealed class Checksum
    {
        public ulong Value { get; private set; } = 0x9E3779B97F4A7C15;
        public void Add(ReadOnlySpan<byte> bytes)
        {
            ulong h = Value ^ (ulong)bytes.Length; var words = MemoryMarshal.Cast<byte, ulong>(bytes);
            foreach (ulong w in words) h = BitOperations.RotateLeft(h ^ w, 29) * 0xBF58476D1CE4E5B9;
            foreach (byte b in bytes[(words.Length * 8)..]) h = BitOperations.RotateLeft(h ^ b, 29) * 0xBF58476D1CE4E5B9;
            Value = h ^ h >> 32;
        }
    }
}
