using System.Text;
using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.SafeTensors;

/// <summary>
/// File-backed SafeTensors reader for checkpoints that do NOT fit in one <c>byte[]</c> (a 2.6 GB DiT is over the
/// 2 GB array limit, and holding a 16 GB model set in managed memory is the thing this class exists to avoid).
/// Only the header is read at <see cref="Open"/>; tensor bytes are streamed from the file to the device in
/// bounded chunks (<see cref="Upload{T}"/>), so peak managed memory is one chunk, never a tensor.
/// <see cref="SafeTensorsParser"/> remains the in-memory path for small files and the browser.
/// </summary>
public sealed class SafeTensorsFileReader : IDisposable
{
    private readonly FileStream _file;
    private readonly Dictionary<string, SafeTensorInfo> _byName;

    /// <summary>Absolute path of the opened file.</summary>
    public string Path { get; }

    /// <summary>All tensors in header order. <see cref="SafeTensorInfo.DataOffset"/> is ABSOLUTE in the file.</summary>
    public IReadOnlyList<SafeTensorInfo> Tensors { get; }

    /// <summary>The optional <c>__metadata__</c> string map (empty when absent).</summary>
    public IReadOnlyDictionary<string, string> Metadata { get; }

    private SafeTensorsFileReader(string path, FileStream file, List<SafeTensorInfo> tensors, Dictionary<string, string> metadata)
    {
        Path = path;
        _file = file;
        Tensors = tensors;
        Metadata = metadata;
        _byName = new Dictionary<string, SafeTensorInfo>(tensors.Count, StringComparer.Ordinal);
        foreach (var t in tensors) _byName[t.Name] = t;
    }

    /// <summary>Open <paramref name="path"/> and parse ONLY the header. Throws on a malformed or truncated file.</summary>
    public static SafeTensorsFileReader Open(string path)
    {
        var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16, FileOptions.RandomAccess);
        try
        {
            Span<byte> lenBytes = stackalloc byte[8];
            ReadExactly(file, 0, lenBytes);
            long headerSize = BitConverter.ToInt64(lenBytes);
            if (headerSize <= 0 || headerSize > 100_000_000 || 8 + headerSize > file.Length)
                throw new InvalidDataException($"'{path}': invalid SafeTensors header size {headerSize} (file is {file.Length} bytes)");

            var headerBytes = new byte[headerSize];
            ReadExactly(file, 8, headerBytes);
            long dataStart = 8 + headerSize;
            var (tensors, metadata) = ParseHeader(path, headerBytes, dataStart, file.Length - dataStart);
            return new SafeTensorsFileReader(path, file, tensors, metadata);
        }
        catch
        {
            file.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Parse a SafeTensors JSON header. <paramref name="dataStart"/> = 8 + header size (offsets become absolute);
    /// <paramref name="dataLength"/> bounds the tensors (-1 when the stream length is unknown). Tensors come back sorted by offset,
    /// so a reader can stream them in file order without seeking.
    /// </summary>
    public static (List<SafeTensorInfo> Tensors, Dictionary<string, string> Metadata) ParseHeader(string name, byte[] headerBytes, long dataStart, long dataLength)
    {
        var header = MLJson.Deserialize<Dictionary<string, JsonElement>>(Encoding.UTF8.GetString(headerBytes))
            ?? throw new InvalidDataException($"'{name}': SafeTensors header is not a JSON object");

        var tensors = new List<SafeTensorInfo>(header.Count);
        var metadata = new Dictionary<string, string>();
        foreach (var (key, value) in header)
        {
            if (key == "__metadata__")
            {
                if (value.ValueKind == JsonValueKind.Object)
                    foreach (var prop in value.EnumerateObject())
                        metadata[prop.Name] = prop.Value.GetString() ?? "";
                continue;
            }
            var shape = value.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            var offsets = value.GetProperty("data_offsets").EnumerateArray().Select(e => e.GetInt64()).ToArray();
            var dtype = value.GetProperty("dtype").GetString() ?? "F32";
            Check(name, key, dtype, shape, offsets, dataLength);
            tensors.Add(new SafeTensorInfo
            {
                Name = key,
                DType = dtype,
                Shape = shape,
                DataOffset = dataStart + offsets[0],
                DataLength = offsets[1] - offsets[0],
            });
        }
        // header order is a dictionary order; sort by file offset so sequential reads stay sequential
        tensors.Sort((a, b) => a.DataOffset.CompareTo(b.DataOffset));
        RequireApart(name, tensors);
        return (tensors, metadata);
    }

    /// <summary>
    /// A tensor's bytes lie in the file, and there are as many as its shape needs (the format demands it): otherwise memory is taken for a shape the file has no values for.
    /// </summary>
    internal static void Check(string name, string key, string dtype, int[] shape, long[] offsets, long dataLength)
    {
        if (offsets.Length != 2 || offsets[0] < 0 || offsets[1] < offsets[0] || (dataLength >= 0 && offsets[1] > dataLength))
            throw new InvalidDataException($"'{name}': tensor '{key}' data_offsets [{string.Join(", ", offsets)}) fall outside the {dataLength} byte data section (truncated download?)");
        if (!Sizes.TryGetValue(dtype, out int size)) return;       // a dtype this reader does not know: whoever reads it decides
        long left = offsets[1] - offsets[0], bytes = size; bool fits = true;
        foreach (int d in shape) if (d == 0) bytes = 0;
        foreach (int d in shape) { fits &= d >= 0 && (d == 0 || bytes <= left / d); if (!fits) break; bytes *= d; }
        if (!fits || bytes != left) throw new InvalidDataException($"'{name}': tensor '{key}' is {dtype} [{string.Join(", ", shape)}] and has {left} bytes");
    }

    /// <summary>The JSON at the start of a SafeTensors stream, which stands behind it afterwards. How long it is only the file itself says, so memory is taken as the bytes come.</summary>
    internal static async Task<byte[]> ReadHeaderAsync(Stream stream, string name, CancellationToken ct)
    {
        var length = new byte[8]; await stream.ReadExactlyAsync(length, ct).ConfigureAwait(false);
        long size = BitConverter.ToInt64(length);
        if (size <= 0 || size > 100_000_000) throw new InvalidDataException($"'{name}': not a SafeTensors file (header size {size})");
        var header = new byte[Math.Min(size, 1 << 20)];
        for (int at = 0; ;)
        {
            await stream.ReadExactlyAsync(header.AsMemory(at), ct).ConfigureAwait(false);
            at = header.Length; if (at == size) return header;
            Array.Resize(ref header, (int)Math.Min(size, 2L * at));
        }
    }

    /// <summary>No two tensors have the same bytes, the format forbids it: a small file could otherwise name them as often as it likes. In the order of the file.</summary>
    internal static void RequireApart(string name, IEnumerable<SafeTensorInfo> tensors)
    {
        long end = 0;
        foreach (var t in tensors)
        {
            if (t.DataLength == 0) continue;
            if (t.DataOffset < end) throw new InvalidDataException($"'{name}': tensor '{t.Name}' begins inside another one");
            end = t.DataOffset + t.DataLength;
        }
    }

    /// <summary>True when the file holds a tensor named <paramref name="name"/>.</summary>
    public bool Has(string name) => _byName.ContainsKey(name);

    /// <summary>The header entry for <paramref name="name"/>; throws <see cref="KeyNotFoundException"/> naming the file.</summary>
    public SafeTensorInfo Get(string name)
        => _byName.TryGetValue(name, out var t) ? t : throw new KeyNotFoundException($"Tensor '{name}' not in '{Path}'");

    /// <summary>Element count of <paramref name="t"/> (product of shape; 1 for a scalar).</summary>
    public static long ElementCount(SafeTensorInfo t) => t.Shape.Aggregate(1L, (a, b) => a * b);

    /// <summary>Bytes per element of a SafeTensors dtype string, or throws for dtypes this reader does not map.</summary>
    public static int BytesPerElement(string dtype) => Sizes.TryGetValue(dtype, out int size) ? size : throw new NotSupportedException($"SafeTensors dtype '{dtype}' has no known element size");

    private static readonly Dictionary<string, int> Sizes = new()
    {
        ["F64"] = 8, ["I64"] = 8, ["U64"] = 8, ["F32"] = 4, ["I32"] = 4, ["U32"] = 4, ["F16"] = 2, ["BF16"] = 2, ["I16"] = 2, ["U16"] = 2,
        ["I8"] = 1, ["U8"] = 1, ["BOOL"] = 1, ["F8_E4M3"] = 1, ["F8_E5M2"] = 1,
    };

    /// <summary>
    /// Read the raw bytes of <paramref name="t"/> from <paramref name="byteOffset"/> (relative to the tensor start)
    /// into <paramref name="destination"/>. Used by the chunked upload; callable directly for small tensors.
    /// </summary>
    public void ReadBytes(SafeTensorInfo t, long byteOffset, Span<byte> destination)
    {
        if (byteOffset < 0 || byteOffset + destination.Length > t.DataLength)
            throw new ArgumentOutOfRangeException(nameof(byteOffset), $"read [{byteOffset}, {byteOffset + destination.Length}) is outside tensor '{t.Name}' ({t.DataLength} bytes)");
        lock (_file) ReadExactly(_file, t.DataOffset + byteOffset, destination);
    }

    /// <summary>
    /// Stream tensor <paramref name="t"/> into <paramref name="destination"/> (a view of at least ElementCount
    /// elements of <typeparamref name="T"/>) in chunks of at most <paramref name="chunkBytes"/>. The element
    /// type must have the same byte width as the stored dtype; this is a byte-exact upload (bf16 stays bf16),
    /// never a conversion, so a bf16 weight lands as <c>ILGPU.BFloat16</c> and an fp16 one as <c>ILGPU.Half</c>.
    /// </summary>
    /// <summary>Profiling: cumulative stopwatch ticks spent reading the file and copying to the device.</summary>
    public static long ReadTicks, CopyTicks;

    public void Upload<T>(SafeTensorInfo t, ArrayView1D<T, Stride1D.Dense> destination,
        int chunkBytes = 32 * 1024 * 1024, CancellationToken cancellationToken = default)
        where T : unmanaged
    {
        int elemBytes = System.Runtime.CompilerServices.Unsafe.SizeOf<T>();
        if (BytesPerElement(t.DType) != elemBytes)
            throw new ArgumentException($"Tensor '{t.Name}' is {t.DType} ({BytesPerElement(t.DType)} B/element) but the destination element type {typeof(T).Name} is {elemBytes} B");
        long count = ElementCount(t);
        if (destination.Length < count)
            throw new ArgumentException($"Destination holds {destination.Length} elements, tensor '{t.Name}' needs {count}");
        int chunkElems = Math.Max(1, chunkBytes / elemBytes);
        var staging = new T[Math.Min(count, chunkElems)];
        for (long done = 0; done < count; done += staging.Length)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int n = (int)Math.Min(staging.Length, count - done);
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            ReadBytes(t, done * elemBytes, System.Runtime.InteropServices.MemoryMarshal.AsBytes(staging.AsSpan(0, n)));
            long t1 = System.Diagnostics.Stopwatch.GetTimestamp();
            // CopyFromCPU is an immediate write (no pending-dispatch dependency), see CLAUDE.md batching rules.
            destination.SubView(done, n).CopyFromCPU(n == staging.Length ? staging : staging[..n]);
            ReadTicks += t1 - t0; CopyTicks += System.Diagnostics.Stopwatch.GetTimestamp() - t1;
        }
    }

    /// <summary>Allocate a device buffer for <paramref name="name"/> and stream it in. Caller owns the buffer.</summary>
    public MemoryBuffer1D<T, Stride1D.Dense> UploadNew<T>(Accelerator accelerator, string name,
        int chunkBytes = 32 * 1024 * 1024, CancellationToken cancellationToken = default)
        where T : unmanaged
    {
        var t = Get(name);
        var buffer = accelerator.Allocate1D<T>(ElementCount(t));
        try
        {
            Upload(t, buffer.View, chunkBytes, cancellationToken);
            return buffer;
        }
        catch
        {
            buffer.Dispose();
            throw;
        }
    }

    private static void ReadExactly(FileStream file, long position, Span<byte> destination)
    {
        file.Position = position;
        file.ReadExactly(destination);
    }

    public void Dispose() => _file.Dispose();
}
