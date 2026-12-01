using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.SafeTensors;

namespace SpawnDev.ILGPU.ML.Trellis2;

/// <summary>
/// One checkpoint's tensors resident on the device in their NATIVE storage type (bf16 stays bf16, fp16 stays fp16),
/// streamed from the file in bounded chunks (<see cref="SafeTensorsFileReader"/>). Dispose frees the whole stage:
/// the pipeline keeps one stage's weights on a 12 GB card at a time.
/// </summary>
public sealed class GpuWeights : IDisposable, IDeviceSized
{
    long IDeviceSized.DeviceBytes => Bytes;

    private readonly Dictionary<string, MemoryBuffer1D<BFloat16, Stride1D.Dense>> _bf16 = new();
    private readonly Dictionary<string, MemoryBuffer1D<global::ILGPU.Half, Stride1D.Dense>> _f16 = new();
    private readonly Dictionary<string, MemoryBuffer1D<float, Stride1D.Dense>> _f32 = new();
    private readonly Dictionary<string, MemoryBuffer1D<uint, Stride1D.Dense>> _u32 = new();   // I32 tensors: packed quantised blocks (FLUX.2 export), reinterpreted as 32-bit words
    private readonly Dictionary<string, MemoryBuffer1D<uint, Stride1D.Dense>> _u8 = new();    // U8 tensors (packed sub-byte codes: NVFP4): the bytes as stored, four to a word, as _f8
    private readonly Dictionary<string, MemoryBuffer1D<uint, Stride1D.Dense>> _f8 = new();    // F8_E4M3 tensors: the bytes as stored, four to a word (byte j = bits 8 * (j & 3) of word j >> 2)
    private readonly Dictionary<string, int[]> _shapes = new();

    /// <summary>The safetensors file's <c>__metadata__</c> strings (empty when it has none).</summary>
    public IReadOnlyDictionary<string, string> Metadata { get; private set; } = new Dictionary<string, string>();

    /// <summary>The model's JSON config (<c>args</c> object of the checkpoint's sibling .json).</summary>
    public JsonElement Args { get; }

    private GpuWeights(JsonElement args) => Args = args;

    /// <summary>
    /// Load <paramref name="basePath"/> + ".safetensors" / ".json" (the checkpoint layout of TRELLIS.2).
    /// <paramref name="filter"/> (name -> keep) lets a caller skip tensors it will never read.
    /// </summary>
    public static GpuWeights Load(Accelerator accelerator, string basePath, Func<string, bool>? filter = null)
    {
        using var json = JsonDocument.Parse(File.ReadAllText(basePath + ".json"));
        return LoadCore(accelerator, basePath + ".safetensors", json.RootElement.GetProperty("args").Clone(), filter);
    }

    /// <summary>Load a bare .safetensors file (a Hugging Face checkpoint has no TRELLIS-style sibling args json); <see cref="Args"/> is empty.</summary>
    public static GpuWeights LoadFile(Accelerator accelerator, string safetensorsPath, Func<string, bool>? filter = null)
    {
        using var empty = JsonDocument.Parse("{}");
        return LoadCore(accelerator, safetensorsPath, empty.RootElement.Clone(), filter);
    }

    private static GpuWeights LoadCore(Accelerator accelerator, string safetensorsPath, JsonElement args, Func<string, bool>? filter)
    {
        var w = new GpuWeights(args);
        try
        {
            using var reader = SafeTensorsFileReader.Open(safetensorsPath);
            w.Metadata = reader.Metadata;
            var prof = Environment.GetEnvironmentVariable("TRELLIS2_PROFILE") == "1"; var psw = System.Diagnostics.Stopwatch.StartNew(); double tUp = 0;
            foreach (var t in reader.Tensors)
            {
                if (prof) psw.Restart();
                if (filter != null && !filter(t.Name)) continue;
                long n = SafeTensorsFileReader.ElementCount(t);
                switch (t.DType)
                {
                    case "BF16":
                        { var b = accelerator.Allocate1D<BFloat16>(n); w._bf16[t.Name] = b; reader.Upload(t, b.View); break; }
                    case "F16":
                        { var b = accelerator.Allocate1D<global::ILGPU.Half>(n); w._f16[t.Name] = b; reader.Upload(t, b.View); break; }
                    case "F32":
                        { var b = accelerator.Allocate1D<float>(n); w._f32[t.Name] = b; reader.Upload(t, b.View); break; }
                    case "I32":
                        { var b = accelerator.Allocate1D<uint>(n); w._u32[t.Name] = b; reader.Upload(t, b.View); break; }
                    default:
                        throw new NotSupportedException($"'{safetensorsPath}': tensor '{t.Name}' is {t.DType}; this loader keeps BF16/F16/F32/I32 native only");
                }
                w._shapes[t.Name] = t.Shape;
                if (prof) tUp += psw.Elapsed.TotalSeconds;
            }
            if (prof) Console.WriteLine($"  [weights] {Path.GetFileName(safetensorsPath)} alloc+upload {tUp:F2}s (read {SafeTensorsFileReader.ReadTicks / (double)System.Diagnostics.Stopwatch.Frequency:F2}s, copy {SafeTensorsFileReader.CopyTicks / (double)System.Diagnostics.Stopwatch.Frequency:F2}s cumulative)");
            accelerator.Fence();
            return w;
        }
        catch
        {
            w.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Load a checkpoint from a STREAM (browser OPFS / HTTP, or any file): the header, then every tensor in file order with no seeking
    /// (gaps are read through when the stream cannot seek), each uploaded in bounded chunks. <paramref name="args"/> becomes <see cref="Args"/>.
    /// </summary>
    public static async Task<GpuWeights> LoadAsync(Accelerator accelerator, Stream stream, JsonElement args, string name = "checkpoint",
        Func<string, bool>? filter = null, CancellationToken cancellationToken = default)
    {
        var w = new GpuWeights(args.Clone());
        try
        {
            var lenBytes = new byte[8];
            await stream.ReadExactlyAsync(lenBytes, cancellationToken);
            long headerSize = BitConverter.ToInt64(lenBytes);
            if (headerSize <= 0 || headerSize > 100_000_000) throw new InvalidDataException($"'{name}': invalid SafeTensors header size {headerSize}");
            var headerBytes = new byte[headerSize];
            await stream.ReadExactlyAsync(headerBytes, cancellationToken);
            long pos = 8 + headerSize;
            long length = -1;
            try { if (stream.CanSeek) length = stream.Length - pos; } catch (NotSupportedException) { }
            var (tensors, metadata) = SafeTensorsFileReader.ParseHeader(name, headerBytes, pos, length);
            w.Metadata = metadata;
            byte[]? skipBuf = null;                      // only a non-seekable stream with gaps between tensors needs it (WASM memory never shrinks: no 16 MiB high-water bump per load)
            foreach (var t in tensors)
            {
                if (filter != null && !filter(t.Name)) continue;
                if (t.DataOffset > pos)
                {
                    long gap = t.DataOffset - pos;
                    if (stream.CanSeek) stream.Seek(gap, SeekOrigin.Current);
                    else { skipBuf ??= new byte[1 << 20]; while (gap > 0) { int r = await stream.ReadAsync(skipBuf.AsMemory(0, (int)Math.Min(skipBuf.Length, gap)), cancellationToken); if (r <= 0) throw new EndOfStreamException(name); gap -= r; } }
                    pos = t.DataOffset;
                }
                long n = SafeTensorsFileReader.ElementCount(t);
                switch (t.DType)
                {
                    case "BF16": { var b = accelerator.Allocate1D<BFloat16>(n); w._bf16[t.Name] = b; await UploadAsync(stream, b, n, cancellationToken); break; }
                    case "F16": { var b = accelerator.Allocate1D<global::ILGPU.Half>(n); w._f16[t.Name] = b; await UploadAsync(stream, b, n, cancellationToken); break; }
                    case "F32": { var b = accelerator.Allocate1D<float>(n); w._f32[t.Name] = b; await UploadAsync(stream, b, n, cancellationToken); break; }
                    case "I32": { var b = accelerator.Allocate1D<uint>(n); w._u32[t.Name] = b; await UploadAsync(stream, b, n, cancellationToken); break; }
                    case "F8_E4M3":
                    case "U8":
                        {
                            // 8-bit floats (ComfyUI's "scaled fp8" files) and bytes (NVFP4's packed codes, Kernels.Nvfp4): kept as stored, packed four bytes to a word; decoded on the device
                            var b = accelerator.Allocate1D<uint>(Math.Max(1, (n + 3) / 4));
                            (t.DType == "U8" ? w._u8 : w._f8)[t.Name] = b;
                            if (n % 4 == 0 && n > 0) await UploadAsync(stream, b, n / 4, cancellationToken);
                            else
                            {
                                // a byte count that is not whole words: the whole words stream (audit V12: the whole tensor went through the host), the last
                                // 1-3 bytes go as one zero-padded word
                                long words = n / 4;
                                if (words > 0) await UploadAsync(stream, b, words, cancellationToken);
                                var last = new byte[4];
                                await stream.ReadExactlyAsync(last.AsMemory(0, (int)(n - words * 4)), cancellationToken);
                                b.View.SubView(words, 1).CopyFromCPU(new[] { BitConverter.ToUInt32(last) });
                            }
                            break;
                        }
                    default: throw new NotSupportedException($"'{name}': tensor '{t.Name}' is {t.DType}; this loader keeps BF16/F16/F32/I32/F8_E4M3/U8 native only");
                }
                pos += t.DataLength;
                w._shapes[t.Name] = t.Shape;
            }
            accelerator.Fence();
            return w;
        }
        catch
        {
            w.Dispose();
            throw;
        }
    }

    // desktop only: a browser buffer's writes go through JS (the stream copy has that path); the array must be exposed (MemoryStream publiclyVisible)
    private static bool TryUploadFromArray<T>(Stream stream, MemoryBuffer1D<T, Stride1D.Dense> dst, long count, long bytes) where T : unmanaged
    {
        if (count <= 0 || bytes > int.MaxValue || OperatingSystem.IsBrowser() || stream is not MemoryStream ms || !ms.TryGetBuffer(out var seg) || ms.Length - ms.Position < bytes) return false;
        var src = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, T>(seg.AsSpan((int)ms.Position, (int)bytes));
        dst.View.CopyFromCPU(ref src[0], count);
        ms.Position += bytes;
        return true;
    }
    private static async Task UploadAsync<T>(Stream stream, MemoryBuffer1D<T, Stride1D.Dense> dst, long count, CancellationToken ct) where T : unmanaged
    {
        int es = System.Runtime.CompilerServices.Unsafe.SizeOf<T>();
        long bytes = count * es;
        // SpawnDev.ILGPU's stream copy: on a browser buffer fed by a JS-backed stream (OPFS cache, fetch ranges) each chunk goes JS -> GPU
        // (queue.writeBuffer) and never through the .NET heap; elsewhere it is a chunked host copy. writeBuffer needs 4-byte multiples, so a
        // tensor whose byte size is not one takes the managed loop below.
        // A source that is ALREADY a host array (StreamedModelWeights' block images): one copy, array to device. The stream copy below would move every byte
        // through a chunk buffer first: 16 GB of extra host copies per LTX-2 model call.
        if (TryUploadFromArray(stream, dst, count, bytes)) return;
        if (bytes % 4 == 0)
        {
            await dst.View.SubView(0, count).CopyFromStreamAsync(stream, cancellationToken: ct);      // count elements, not the whole buffer (a U8 tensor's padded last word)
            return;
        }
        // a byte size that is not whole words (an odd-count bf16 / f16 tensor): the whole-word PREFIX still streams (JS -> GPU in a browser), and only the
        // last element (2 bytes) is a host write (audit V12, 2026-11-30: the whole tensor went through managed chunks)
        if (es == 2 && count > 1)
        {
            await dst.View.SubView(0, count - 1).CopyFromStreamAsync(stream, cancellationToken: ct);
            var tail = new byte[2];
            await stream.ReadExactlyAsync(tail, ct);
            dst.View.SubView(count - 1, 1).CopyFromCPU(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, T>(tail.AsSpan()).ToArray());
            return;
        }
        // any other element size whose bytes are not whole words (none in use today): bounded managed pieces
        var buf = new byte[Math.Min(bytes, 1 << 20)];
        var staging = new T[Math.Min(count, buf.Length / es)];
        for (long done = 0; done < count;)
        {
            int n = (int)Math.Min(staging.Length, count - done);
            await stream.ReadExactlyAsync(buf.AsMemory(0, n * es), ct);
            System.Runtime.InteropServices.MemoryMarshal.Cast<byte, T>(buf.AsSpan(0, n * es)).CopyTo(staging);
            dst.View.SubView(done, n).CopyFromCPU(n == staging.Length ? staging : staging[..n]);   // an immediate write on every backend
            done += n;
        }
    }

    public IEnumerable<string> Names => _shapes.Keys;
    public bool Has(string name) => _shapes.ContainsKey(name);
    public int[] Shape(string name) => _shapes.TryGetValue(name, out var s) ? s : throw new KeyNotFoundException($"weight '{name}' not loaded");

    /// <summary>The bf16 tensor <paramref name="name"/> (throws when it is absent or stored as fp16).</summary>
    public ArrayView1D<BFloat16, Stride1D.Dense> BF16(string name)
        => _bf16.TryGetValue(name, out var b) ? b.View : throw new KeyNotFoundException($"bf16 weight '{name}' not loaded");

    public ArrayView1D<global::ILGPU.Half, Stride1D.Dense> F16(string name)
        => _f16.TryGetValue(name, out var b) ? b.View : throw new KeyNotFoundException($"fp16 weight '{name}' not loaded");

    public ArrayView1D<float, Stride1D.Dense> F32(string name)
        => _f32.TryGetValue(name, out var b) ? b.View : throw new KeyNotFoundException($"fp32 weight '{name}' not loaded");

    /// <summary>The 32-bit-word tensor <paramref name="name"/> (an I32 tensor: packed quantised blocks).</summary>
    public ArrayView1D<uint, Stride1D.Dense> U32(string name)
        => _u32.TryGetValue(name, out var b) ? b.View : throw new KeyNotFoundException($"32-bit word weight '{name}' not loaded");
    public bool IsU32(string name) => _u32.ContainsKey(name);
    /// <summary>The bytes of an F8_E4M3 tensor as stored, four to a word (byte j = bits 8 * (j &amp; 3) of word j >> 2); the element count is the product of <see cref="Shape"/>.</summary>
    public ArrayView1D<uint, Stride1D.Dense> F8Words(string name)
        => _f8.TryGetValue(name, out var b) ? b.View : throw new KeyNotFoundException($"8-bit float weight '{name}' not loaded");
    /// <summary>True when the tensor was stored (and is held) as 8-bit floats (F8_E4M3).</summary>
    public bool IsF8(string name) => _f8.ContainsKey(name);
    /// <summary>The bytes of a U8 tensor as stored, four to a word (byte j = bits 8 * (j &amp; 3) of word j >> 2), e.g. NVFP4's packed 4-bit codes.</summary>
    public ArrayView1D<uint, Stride1D.Dense> U8Words(string name)
        => _u8.TryGetValue(name, out var b) ? b.View : throw new KeyNotFoundException($"byte weight '{name}' not loaded");
    /// <summary>True when the tensor was stored (and is held) as bytes (U8).</summary>
    public bool IsU8(string name) => _u8.ContainsKey(name);
    public bool IsBF16(string name) => _bf16.ContainsKey(name);

    /// <summary>True when the tensor was stored (and is held) as fp32.</summary>
    public bool IsF32(string name) => _f32.ContainsKey(name);
    public bool IsF16(string name) => _f16.ContainsKey(name);

    // ---- load-time adapters (another export layout -> ours: Wan.WanComfyFormat). Each returns the buffer it displaced, NOT disposed: a kernel queued
    // ---- on it may still be pending (WebGPU batches dispatches), so the caller disposes it after a SynchronizeAsync.
    /// <summary>Put an fp16 tensor (replacing one of that name in any precision); returns the displaced buffer for the caller to dispose after the device is idle.</summary>
    internal IDisposable? SetF16(string name, MemoryBuffer1D<global::ILGPU.Half, Stride1D.Dense> buffer, int[] shape)
    {
        var old = Detach(name);
        _f16[name] = buffer; _shapes[name] = shape;
        return ReferenceEquals(old, buffer) ? null : old;
    }
    /// <summary>Put an fp32 tensor (replacing one of that name in any precision); returns the displaced buffer for the caller to dispose after the device is idle.</summary>
    internal IDisposable? SetF32(string name, MemoryBuffer1D<float, Stride1D.Dense> buffer, int[] shape)
    {
        var old = Detach(name);
        _f32[name] = buffer; _shapes[name] = shape;
        return ReferenceEquals(old, buffer) ? null : old;
    }
    /// <summary>Put a bf16 tensor (replacing one of that name in any precision); returns the displaced buffer for the caller to dispose after the device is idle.</summary>
    internal IDisposable? SetBF16(string name, MemoryBuffer1D<BFloat16, Stride1D.Dense> buffer, int[] shape)
    {
        var old = Detach(name);
        _bf16[name] = buffer; _shapes[name] = shape;
        return ReferenceEquals(old, buffer) ? null : old;
    }
    /// <summary>Put an 8-bit float (F8_E4M3) tensor, its bytes four to a word as loaded (replacing one of that name in any precision); returns the displaced buffer for the caller to dispose after the device is idle.</summary>
    internal IDisposable? SetF8(string name, MemoryBuffer1D<uint, Stride1D.Dense> words, int[] shape)
    {
        var old = Detach(name);
        _f8[name] = words; _shapes[name] = shape;
        return ReferenceEquals(old, words) ? null : old;
    }
    /// <summary>Drop a tensor from the set; returns its buffer for the caller to dispose after the device is idle.</summary>
    internal IDisposable? Remove(string name) { var old = Detach(name); _shapes.Remove(name); return old; }
    /// <summary>Give tensor <paramref name="from"/> the name <paramref name="to"/> (the buffer moves, nothing is copied; <paramref name="to"/> must not exist).</summary>
    internal void Rename(string from, string to)
    {
        if (from == to) return;
        if (_shapes.ContainsKey(to)) throw new InvalidOperationException($"'{to}' already exists (renaming '{from}')");
        if (!_shapes.Remove(from, out var shape)) throw new KeyNotFoundException(from);
        _shapes[to] = shape;
        if (_bf16.Remove(from, out var a)) _bf16[to] = a;
        else if (_f16.Remove(from, out var b)) _f16[to] = b;
        else if (_f32.Remove(from, out var c)) _f32[to] = c;
        else if (_u32.Remove(from, out var d)) _u32[to] = d;
        else if (_f8.Remove(from, out var e)) _f8[to] = e;
        else if (_u8.Remove(from, out var f)) _u8[to] = f;
    }
    /// <summary>A new shape for the same elements in the same order (a reshape: no data moves).</summary>
    internal void SetShape(string name, int[] shape) { if (!_shapes.ContainsKey(name)) throw new KeyNotFoundException(name); _shapes[name] = shape; }
    private IDisposable? Detach(string name)
    {
        if (_bf16.Remove(name, out var a)) return a;
        if (_f16.Remove(name, out var b)) return b;
        if (_f32.Remove(name, out var c)) return c;
        if (_u32.Remove(name, out var d)) return d;
        if (_f8.Remove(name, out var e)) return e;
        if (_u8.Remove(name, out var f)) return f;
        return null;
    }

    /// <summary>Total device bytes held.</summary>
    public long Bytes => _bf16.Values.Sum(b => b.Length * 2L) + _f16.Values.Sum(b => b.Length * 2L) + _f32.Values.Sum(b => b.Length * 4L) + _u32.Values.Sum(b => b.Length * 4L) + _f8.Values.Sum(b => b.Length * 4L) + _u8.Values.Sum(b => b.Length * 4L);

    public void Dispose()
    {
        foreach (var b in _bf16.Values) b.Dispose();
        foreach (var b in _f16.Values) b.Dispose();
        foreach (var b in _f32.Values) b.Dispose();
        foreach (var b in _u32.Values) b.Dispose();
        foreach (var b in _f8.Values) b.Dispose();
        foreach (var b in _u8.Values) b.Dispose();
        _bf16.Clear(); _f16.Clear(); _f32.Clear(); _u32.Clear(); _f8.Clear(); _u8.Clear(); _shapes.Clear();
    }
}
