using System.Buffers.Binary;
using System.IO.Compression;
using SpawnDev.ILGPU.ML.SafeTensors;

namespace SpawnDev.ILGPU.ML.PyTorch;

/// <summary>
/// Reads PyTorch checkpoints (.pt, .pth, .bin). Since version 1.6 torch.save writes a zip archive: <c>data.pkl</c> says which tensors there are, <c>data/0</c>, <c>data/1</c>, ... hold their values. Before, a file was a row of
/// pickles with the values behind them; both are read. No Python runs and no code in a file is executed (<see cref="PickleReader"/>).
/// </summary>
public static class PyTorchLoader
{
    /// <summary>What the files of torch.save before version 1.6 begin with: a pickle of the number 0x1950a86a20f9469cfc6c.</summary>
    private static ReadOnlySpan<byte> OldMagic => [0x80, 0x02, 0x8A, 0x0A, 0x6C, 0xFC, 0x9C, 0x46, 0xF9, 0x20, 0x6A, 0xA8, 0x50, 0x19, 0x2E];

    /// <summary>True for the first bytes of a zip archive, and of a file torch.save wrote before version 1.6.</summary>
    public static bool IsPyTorchCheckpoint(byte[] data) => data.AsSpan().StartsWith("PK\x03\x04"u8) || data.AsSpan().StartsWith(OldMagic);

    /// <summary>Reads a checkpoint: the list of its tensors and the bytes of their storages.</summary>
    public static PyTorchCheckpoint Parse(byte[] data)
    {
        if (data.AsSpan().StartsWith(OldMagic)) return ParseOld(data);
        var checkpoint = new PyTorchCheckpoint { RawData = data };
        using var zip = new ZipArchive(new MemoryStream(data, writable: false), ZipArchiveMode.Read);
        var files = new Formats.ZipUnpacker(data.Length);
        foreach (var entry in zip.Entries)
        {
            string path = entry.FullName, name = entry.Name;
            if (name == "data.pkl") checkpoint.PickleData = files.Unpack(entry);                            // a TorchScript archive has constants.pkl as well
            else if (name == "config.json") { using var reader = new StreamReader(new MemoryStream(files.Unpack(entry))); checkpoint.ConfigJson = reader.ReadToEnd(); }
            else if (name == "byteorder") { if (files.Unpack(entry).AsSpan().StartsWith("big"u8)) throw new NotSupportedException("PyTorch: a checkpoint written on a machine that stores the highest byte first"); }
            else if (name.Length > 0 && path.EndsWith("/data/" + name, StringComparison.Ordinal)) checkpoint.DataFiles[name] = files.Unpack(entry);
        }
        if (checkpoint.PickleData != null) checkpoint.Tensors = PickleReader.ReadTensors(checkpoint.PickleData);
        checkpoint.TensorNames = checkpoint.Tensors.Select(t => t.Name).ToList();
        return checkpoint;
    }

    /// <summary>The format before PyTorch 1.6: pickles of a magic number, a version, the machine, the object and the keys of its storages, then each storage: how many values, and the values.</summary>
    private static PyTorchCheckpoint ParseOld(byte[] data)
    {
        var pickles = new PickleReader.Unpickler(data, OldMagic.Length);
        if (pickles.Read() is not 1001L) throw new NotSupportedException("PyTorch: an old checkpoint of an unknown version");
        if (pickles.Read() is PickleReader.Dict machine && machine.Items.TryGetValue("little_endian", out var little) && little is false) throw new NotSupportedException("PyTorch: a checkpoint written on a machine that stores the highest byte first");
        int from = pickles.Position; object? root = pickles.Read(); int to = pickles.Position;
        var checkpoint = new PyTorchCheckpoint { RawData = data, PickleData = data[from..to], Tensors = PickleReader.TensorsOf(root, to - from) };
        checkpoint.TensorNames = checkpoint.Tensors.Select(t => t.Name).ToList();
        if (pickles.Read() is not List<object?> keys) throw new InvalidDataException("PyTorch: the old checkpoint does not name its storages");
        long at = pickles.Position;
        foreach (var key in keys)
        {
            string name = Convert.ToString(key, System.Globalization.CultureInfo.InvariantCulture) ?? "";
            if (at > data.Length - 8 || !pickles.Storages.TryGetValue(name, out var storage)) throw new InvalidDataException($"PyTorch: storage '{name}' is missing");
            long values = BinaryPrimitives.ReadInt64LittleEndian(data.AsSpan((int)at, 8)); at += 8;
            int size = Form(PickleReader.TypeOf(storage.Type)).Size; if (size == 0) throw new NotSupportedException($"PyTorch: storage '{name}' holds {storage.Type}");
            if (values < 0 || values > (data.Length - at) / size) throw new InvalidDataException($"PyTorch: storage '{name}' of {values:N0} values ends behind the file");
            if (!checkpoint.DataFiles.TryAdd(name, data[(int)at..(int)(at + values * size)])) throw new InvalidDataException($"PyTorch: storage '{name}' twice");
            at += values * size;
        }
        return checkpoint;
    }

    /// <summary>SafeTensors' name of a type of PyTorch and the bytes of a value; ("", 0) for types only PyTorch has (complex numbers, quantized ones).</summary>
    internal static (string Name, int Size) Form(string dtype) => dtype switch
    {
        "float32" => ("F32", 4), "float16" => ("F16", 2), "bfloat16" => ("BF16", 2), "float64" => ("F64", 8), "int64" => ("I64", 8), "int32" => ("I32", 4), "int16" => ("I16", 2), "int8" => ("I8", 1), "uint8" => ("U8", 1),
        "uint16" => ("U16", 2), "uint32" => ("U32", 4), "bool" => ("BOOL", 1), "float8_e4m3fn" => ("F8_E4M3", 1), "float8_e5m2" => ("F8_E5M2", 1), _ => ("", 0),
    };

    /// <summary>
    /// The weights as a SafeTensors file describes them, so that everything that reads those reads a checkpoint. The bytes stay where they are; only a tensor whose values do not lie one after the other (saved as a view: transposed,
    /// expanded, every second column) gets its own copy. Tensors of types SafeTensors does not know are left out.
    /// </summary>
    public static SafeTensorsFile ToSafeTensors(PyTorchCheckpoint checkpoint)
    {
        // tensors may share their values, and whoever loads them gives each its own memory
        long given = 0, most = 4 * checkpoint.DataFiles.Values.Sum(f => (long)f.Length) + (1 << 20); var tensors = new List<SafeTensorInfo>();
        foreach (var t in checkpoint.Tensors)
        {
            var (type, size) = Form(t.DType); if (size == 0) continue;
            if (!checkpoint.DataFiles.TryGetValue(t.StorageKey, out var bytes)) throw new InvalidDataException($"PyTorch: the values of '{t.Name}' are missing (storage '{t.StorageKey}')");
            var (count, inRow) = Extent(t, bytes.Length / size);
            if ((given += count * size) > most) throw new InvalidDataException("PyTorch: the tensors are the same bytes over and over");
            var info = new SafeTensorInfo { Name = t.Name, DType = type, Shape = Array.ConvertAll(t.Shape, d => checked((int)d)), ShardData = bytes, DataOffset = t.Offset * size, DataLength = count * size };
            if (!inRow) { info.ShardData = InRow(t, bytes, size, count); info.DataOffset = 0; }
            tensors.Add(info);
        }
        return new SafeTensorsFile { Tensors = tensors.ToArray() };
    }

    /// <summary>How many values a tensor has and whether they lie one after the other. Refused when one of them is outside its storage, which has <paramref name="stored"/> of them.</summary>
    internal static (long Count, bool InRow) Extent(PickleReader.TensorMeta t, long stored)
    {
        InvalidDataException Wrong() => new($"PyTorch: tensor '{t.Name}' of ({string.Join(",", t.Shape)}), steps ({string.Join(",", t.Stride)}), from value {t.Offset} on, and its storage has {stored}");
        if (t.Offset < 0 || t.Stride.Length != 0 && t.Stride.Length != t.Shape.Length || t.Shape.Any(d => d < 0 || d > int.MaxValue) || t.Stride.Any(s => s < 0)) throw Wrong();
        if (t.Shape.Contains(0)) return (0, true);
        long count = 1, last = 0; bool inRow = true;
        for (int i = t.Shape.Length - 1; i >= 0; i--)
        {
            long side = t.Shape[i], step = t.Stride.Length == 0 ? count : t.Stride[i];
            if (side == 1) continue;                                                // its step is never taken, and PyTorch writes any number there
            inRow &= step == count;
            if (step > stored || side > (1L << 40) / count) throw Wrong();          // so that nothing below wraps around: a tensor of 2^40 values is none
            last += (side - 1) * step; count *= side;
            if (last >= stored) throw Wrong();
        }
        return t.Offset <= stored - 1 - last ? (count, inRow) : throw Wrong();
    }

    /// <summary>The values of a view, one after the other.</summary>
    private static byte[] InRow(PickleReader.TensorMeta t, byte[] bytes, int size, long count)
    {
        var row = new byte[checked((int)(count * size))]; var at = new long[t.Shape.Length]; long from = t.Offset;
        for (int to = 0; to < row.Length; to += size)
        {
            bytes.AsSpan((int)(from * size), size).CopyTo(row.AsSpan(to));
            for (int i = at.Length - 1; i >= 0; i--) { from += t.Stride[i]; if (++at[i] < t.Shape[i]) break; from -= at[i] * t.Stride[i]; at[i] = 0; }
        }
        return row;
    }

    /// <summary>A line about the checkpoint.</summary>
    public static string GetSummary(PyTorchCheckpoint checkpoint) =>
        $"PyTorch checkpoint: {checkpoint.DataFiles.Count} data files, {checkpoint.TensorNames.Count} tensors, {checkpoint.DataFiles.Values.Sum(d => (long)d.Length) / 1024.0 / 1024.0:F1} MB data";
}

/// <summary>A PyTorch checkpoint: its tensors and the bytes they point into.</summary>
public class PyTorchCheckpoint
{
    /// <summary>The whole file.</summary>
    public byte[] RawData { get; set; } = Array.Empty<byte>();
    /// <summary>The pickle that describes the saved object.</summary>
    public byte[]? PickleData { get; set; }
    /// <summary>The model's config.json, when somebody put it into the archive.</summary>
    public string? ConfigJson { get; set; }
    /// <summary>The storages by their keys: what the tensors point into.</summary>
    public Dictionary<string, byte[]> DataFiles { get; set; } = new();
    /// <summary>The tensors: name, type, shape and place.</summary>
    public List<PickleReader.TensorMeta> Tensors { get; set; } = new();
    /// <summary>The names of <see cref="Tensors"/>.</summary>
    public List<string> TensorNames { get; set; } = new();
}
