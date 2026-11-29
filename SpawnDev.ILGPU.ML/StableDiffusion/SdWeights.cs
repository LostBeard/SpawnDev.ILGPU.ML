using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.SafeTensors;

namespace SpawnDev.ILGPU.ML.StableDiffusion;

using HV = ArrayView1D<global::ILGPU.Half, Stride1D.Dense>;

/// <summary>How a checkpoint tensor is stored on the device.</summary>
public enum SdLayout
{
    /// <summary>As in the file (row-major).</summary>
    AsIs,
    /// <summary>A convolution weight [cout, cin, kH, kW] permuted to the gather layout [cout, kH * kW, cin] of the convolution GEMM (a 1x1 kernel is the same bytes either way).</summary>
    ConvGather,
    /// <summary>A 2-D tensor [rows, cols] transposed to [cols, rows] (OpenCLIP's text_projection is applied as x @ P; the linear kernels take [out, in]); a higher-rank
    /// tensor [d0, d1, ...] as [d1 * d2 * ..., d0] (a ConvTranspose2d weight [cin, cout, k, k] -> [cout * k * k, cin]).</summary>
    Transpose,
}

/// <summary>
/// One model's tensors (UNet, text encoder or VAE) resident on the device as fp16, whatever the file stored (fp32, fp16 or bf16 are converted on the device as they stream in).
/// Names are the loader's INTERNAL names (the original LDM names with the component prefix removed, text encoders normalised to one naming). <see cref="Dispose"/> frees them.
/// </summary>
public sealed class SdWeights : IDisposable
{
    private readonly Dictionary<string, MemoryBuffer1D<global::ILGPU.Half, Stride1D.Dense>> _t = new();
    private readonly Dictionary<string, int[]> _shapes = new();

    public IEnumerable<string> Names => _shapes.Keys;
    public bool Has(string name) => _shapes.ContainsKey(name);
    public int[] Shape(string name) => _shapes.TryGetValue(name, out var s) ? s : throw new KeyNotFoundException($"weight '{name}' not loaded");

    /// <summary>The fp16 tensor <paramref name="name"/>.</summary>
    public HV this[string name] => _t.TryGetValue(name, out var b) ? b.View : throw new KeyNotFoundException($"weight '{name}' not loaded");

    /// <summary>The tensor if it exists (an optional bias).</summary>
    public HV? Opt(string name) => _t.TryGetValue(name, out var b) ? b.View : null;

    /// <summary>Device bytes held.</summary>
    public long Bytes => _t.Values.Sum(b => b.Length * 2L);

    private readonly Dictionary<string, MemoryBuffer1D<float, Stride1D.Dense>> _f32 = new();

    /// <summary>
    /// Keep the full precision of a file's fp32 tensors (set for VAEs): each fp32 tensor is stored as its fp16 value plus <c>name.lo</c> = fp16(value - fp16(value)), the low
    /// half, which the convolutions add in a second pass (22 bits of mantissa instead of 11; <see cref="Lo"/>), and 1-D tensors are also kept as fp32 (<see cref="F32"/>).
    /// MEASURED (FLUX.1's ae encoder against the fp32 reference, 2026-11-14): fp16 weights put the latent 3e-3 to 5e-3 away with a few cells off by up to 0.6; the conv weights,
    /// biases and norm parameters at full precision bring it to 1.5e-4 (the attention's fp16 weights change nothing measurable).
    /// </summary>
    public bool KeepLowHalves { get; init; }

    /// <summary>The low fp16 half of an fp32 tensor (<see cref="KeepLowHalves"/>), or null.</summary>
    public HV? Lo(string name) => _t.TryGetValue(name + ".lo", out var b) ? b.View : null;

    /// <summary>
    /// The fp32 copy of a 1-D tensor the file stored as fp32 (norm gammas / betas, biases), or null. MEASURED (FLUX.1's ae encoder, 2026-11-14): the fp16 rounding of the
    /// GroupNorm parameters alone put the encode 4.6e-3 from the fp32 reference, with a few latent cells off by up to 0.6; fp32 norms bring it to 1.8e-3 and remove the spots.
    /// </summary>
    public ArrayView1D<float, Stride1D.Dense>? F32(string name) => _f32.TryGetValue(name, out var b) ? b.View : null;

    internal void AddF32(string name, MemoryBuffer1D<float, Stride1D.Dense> buffer)
    {
        if (_f32.Remove(name, out var old)) old.Dispose();
        _f32[name] = buffer;
    }

    internal void Add(string name, MemoryBuffer1D<global::ILGPU.Half, Stride1D.Dense> buffer, int[] shape)
    {
        if (_t.Remove(name, out var old)) old.Dispose();
        _t[name] = buffer; _shapes[name] = shape;
    }

    /// <summary>Hand tensor <paramref name="name"/> to another store under <paramref name="newName"/> (the buffer moves, nothing is copied).</summary>
    internal void MoveTo(string name, SdWeights other, string newName)
    {
        if (!_t.Remove(name, out var b)) throw new KeyNotFoundException(name);
        var shape = _shapes[name]; _shapes.Remove(name);
        other.Add(newName, b, shape);
    }

    internal void Remove(string name)
    {
        if (_t.Remove(name, out var b)) b.Dispose();
        _shapes.Remove(name);
    }

    /// <summary>
    /// Concatenate tensors along their first dimension into one new tensor (the q, k and v projections of an attention become one [3C, C] matrix: one GEMM instead of three)
    /// and drop the parts. Every part must exist; a missing part leaves everything as it was and returns false.
    /// </summary>
    internal async Task<bool> FuseAsync(Accelerator acc, string fused, params string[] parts)
    {
        foreach (var p in parts) if (!Has(p)) return false;
        var first = Shape(parts[0]);
        int rows = 0; long cols = 1;
        for (int i = 1; i < first.Length; i++) cols *= first[i];
        foreach (var p in parts) rows += Shape(p)[0];
        var buf = acc.Allocate1D<global::ILGPU.Half>(rows * cols);
        long at = 0;
        foreach (var p in parts)
        {
            var v = this[p];
            buf.View.SubView(at, v.Length).CopyFrom(v);
            at += v.Length;
        }
        var shape = (int[])first.Clone(); shape[0] = rows;
        await acc.SynchronizeAsync();               // the parts may only go once the copies ran (a browser batches them; Wasm runs them on workers)
        int row = 0;
        foreach (var p in parts) { int r = Shape(p)[0]; _fusedParts[p] = (fused, row, r); row += r; Remove(p); }
        Add(fused, buf, shape);
        return true;
    }

    private readonly Dictionary<string, (string Fused, int RowOffset, int Rows)> _fusedParts = new();

    /// <summary>
    /// Where a tensor of the file now lives: itself, or rows [RowOffset, RowOffset + Rows) of the fused tensor it went into (a LoRA for <c>attn1.to_k.weight</c> patches
    /// rows C..2C of <c>attn1.qkv.weight</c>). Null when the tensor is not held.
    /// </summary>
    internal (string Name, int RowOffset, int Rows)? Locate(string name)
    {
        if (_fusedParts.TryGetValue(name, out var f)) return (f.Fused, f.RowOffset, f.Rows);
        return Has(name) ? (name, 0, Shape(name)[0]) : null;
    }

    /// <summary>The file-level names this store answers for: the held tensors and the parts fused into them.</summary>
    internal IEnumerable<string> SourceNames => _shapes.Keys.Concat(_fusedParts.Keys);

    /// <summary>
    /// Every file-level tensor as it lives now: a held tensor whole (row 0, all rows), a part fused away as its rows of the fused tensor. The fused tensors themselves are
    /// not listed (their parts are). What a saved file is written from.
    /// </summary>
    internal IEnumerable<(string Source, string Tensor, int RowOffset, int Rows)> Sources()
    {
        var fused = new HashSet<string>(_fusedParts.Values.Select(f => f.Fused), StringComparer.Ordinal);
        foreach (var n in _shapes.Keys) if (!fused.Contains(n) && !n.EndsWith(".lo", StringComparison.Ordinal)) yield return (n, n, 0, _shapes[n].Length == 0 ? 1 : _shapes[n][0]);   // low halves are not file tensors
        foreach (var (p, f) in _fusedParts) yield return (p, f.Fused, f.RowOffset, f.Rows);
    }

    public void Dispose()
    {
        foreach (var b in _t.Values) b.Dispose();
        foreach (var b in _f32.Values) b.Dispose();
        _t.Clear(); _shapes.Clear(); _f32.Clear();
    }
}

/// <summary>
/// Streams a safetensors file once, front to back (no seeking: browser OPFS / HTTP streams work), sending every tensor the <c>route</c> function claims to its <see cref="SdWeights"/>
/// as fp16. fp16 tensors that keep their layout go straight from the stream into their device buffer; everything else (fp32, bf16, permuted or transposed) goes through one
/// reused device staging buffer and a conversion kernel, so the device never holds more than the fp16 weights plus the largest single tensor.
/// </summary>
internal sealed class SdTensorStreamer : IDisposable
{
    private readonly Accelerator _acc;
    private MemoryBuffer1D<uint, Stride1D.Dense>? _staging;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, HV, int, int, int>? _fromF32;
    private Action<Index1D, HV, HV, int, int, int>? _fromF16;
    private Action<Index1D, ArrayView1D<BFloat16, Stride1D.Dense>, HV, int, int, int>? _fromBf16;

    public SdTensorStreamer(Accelerator acc) => _acc = acc;

    // dst index i in the target layout -> source index. layout 0 as is, 1 conv gather ([co][t][ci] <- [co][ci][t]), 2 transpose ([c][r] <- [r][c]); a = cin or cols, b = taps or rows.
    // 32-bit: a launch is at most 2^31 elements (the largest SD tensor, SDXL's token table, is 63 M), and WGSL has no native 64-bit integers (emulated: slower to compile and to run).
    private static int SourceIndex(int i, int layout, int a, int b)
    {
        if (layout == 1)
        {
            int ci = i % a, t = i / a % b, co = i / (a * b);
            return (co * a + ci) * b + t;
        }
        if (layout == 2)
        {
            int r = i % b, c = i / b;       // dst [cols = a][rows = b]
            return r * a + c;
        }
        return i;
    }
    private static void FromF32Impl(Index1D i, ArrayView1D<float, Stride1D.Dense> src, HV dst, int layout, int a, int b)
        => dst[i] = PrecisionConvert.ConvertFromSingle<global::ILGPU.Half>(src[SourceIndex(i, layout, a, b)]);
    private static void FromF32LoImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> src, HV dst, int layout, int a, int b)
    {
        float v = src[SourceIndex(i, layout, a, b)];
        float hi = PrecisionConvert.ConvertToSingle(PrecisionConvert.ConvertFromSingle<global::ILGPU.Half>(v));
        dst[i] = PrecisionConvert.ConvertFromSingle<global::ILGPU.Half>(v - hi);         // the part fp16 dropped (exact: v - hi is representable in fp32)
    }
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, HV, int, int, int>? _fromF32Lo;

    /// <summary>
    /// The loader's fp32 -> (hi, lo) fp16 split on the device, as <see cref="KeepLowHalves"/> stores an fp32 weight: hi = fp16(v), lo = fp16(v - hi). For the gate that every
    /// backend's float -> Half conversion rounds (an identity conversion leaves lo all zero: SpawnDev.ILGPU before 5.4.32 on OpenCL, Wasm and WebGL).
    /// </summary>
    /// <summary>The loader's source index for a destination element (for the split gate's host reference).</summary>
    internal static int SourceIndexForTests(int i, int layout, int a, int b) => SourceIndex(i, layout, a, b);

    internal static void SplitHiLo(Accelerator acc, ArrayView1D<float, Stride1D.Dense> src, HV hi, HV lo, int layout = 0, int a = 0, int b = 0)
    {
        var k = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, HV, int, int, int>(FromF32Impl);
        var kl = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, HV, int, int, int>(FromF32LoImpl);
        k((int)src.Length, src, hi, layout, a, b);
        kl((int)src.Length, src, lo, layout, a, b);
    }
    private static void FromF16Impl(Index1D i, HV src, HV dst, int layout, int a, int b)
        => dst[i] = src[SourceIndex(i, layout, a, b)];
    private static void FromBf16Impl(Index1D i, ArrayView1D<BFloat16, Stride1D.Dense> src, HV dst, int layout, int a, int b)
        => dst[i] = PrecisionConvert.ConvertFromSingle<global::ILGPU.Half>(PrecisionConvert.ConvertToSingle(src[SourceIndex(i, layout, a, b)]));

    /// <summary>A tensor's destination: the store, the internal name and the layout. A null store = a tiny tensor (a LoRA alpha) read to the host: <c>onScalar</c> gets its first value.</summary>
    public readonly record struct Target(SdWeights? Store, string Name, SdLayout Layout);

    /// <summary>
    /// Stream every tensor of <paramref name="tensors"/> (the parsed header, in file order) from <paramref name="stream"/> positioned just after the header (<paramref name="pos"/> = its
    /// absolute offset). <paramref name="route"/> returns the destination or null (skipped: read through, never uploaded). <paramref name="onBytes"/> reports the absolute stream position.
    /// </summary>
    public async Task StreamAsync(Stream stream, IReadOnlyList<SafeTensorInfo> tensors, long pos, Func<string, Target?> route, Action<long>? onBytes, CancellationToken ct,
        Action<string, float>? onScalar = null)
    {
        var ordered = tensors.OrderBy(t => t.DataOffset).ToList();
        long staging = 0;
        var targets = new Target?[ordered.Count];
        for (int i = 0; i < ordered.Count; i++)
        {
            var t = ordered[i];
            targets[i] = route(t.Name);
            if (targets[i] is { Store: not null } tg && (t.DType != "F16" || tg.Layout != SdLayout.AsIs)) staging = Math.Max(staging, t.DataLength);
            if (targets[i] is { Store: null } && t.DataLength > 64) throw new InvalidDataException($"tensor '{t.Name}' ({t.DataLength} bytes) is too big to read to the host");
            if (targets[i] != null && t.DType is not ("F16" or "F32" or "BF16"))
                throw new NotSupportedException($"tensor '{t.Name}' is {t.DType}: a Stable Diffusion checkpoint holds F32, F16 or BF16 weights");
        }
        if (staging > 0) _staging = _acc.Allocate1D<uint>((staging + 3) / 4);
        byte[]? skipBuf = null;
        for (int i = 0; i < ordered.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            var t = ordered[i];
            if (targets[i] is not { } tg)
            {
                continue;                                     // skipped: the gap is read through when the next claimed tensor comes
            }
            if (t.DataOffset > pos)
            {
                long gap = t.DataOffset - pos;
                if (stream.CanSeek) stream.Seek(gap, SeekOrigin.Current);
                else { skipBuf ??= new byte[1 << 20]; while (gap > 0) { int r = await stream.ReadAsync(skipBuf.AsMemory(0, (int)Math.Min(skipBuf.Length, gap)), ct); if (r <= 0) throw new EndOfStreamException(t.Name); gap -= r; } }
                pos = t.DataOffset;
            }
            long n = SafeTensorsFileReader.ElementCount(t);
            if (tg.Store == null)
            {
                var raw = new byte[t.DataLength];
                await stream.ReadExactlyAsync(raw, ct);
                float v = t.DType switch
                {
                    "F32" => BitConverter.ToSingle(raw, 0),
                    "F16" => (float)BitConverter.ToHalf(raw, 0),
                    _ => BitConverter.Int32BitsToSingle(BitConverter.ToUInt16(raw, 0) << 16),
                };
                onScalar?.Invoke(tg.Name, v);
                pos += t.DataLength;
                continue;
            }
            var shape = t.Shape;
            int layout = 0, a = 1, b = 1;
            int[] outShape = shape;
            if (tg.Layout == SdLayout.ConvGather && shape.Length == 4 && shape[2] * shape[3] > 1)
            {
                layout = 1; a = shape[1]; b = shape[2] * shape[3];
            }
            else if (tg.Layout == SdLayout.Transpose)
            {
                // [d0, d1, ...] as the 2-D [d0, d1 * d2 * ...] (a ConvTranspose2d weight [cin, cout, k, k] -> [cout * k * k, cin]: the per-pixel linear of a non-overlapping one)
                if (shape.Length < 2) throw new InvalidDataException($"'{t.Name}': a transposed tensor must be at least 2-D");
                int cols = 1;
                for (int d = 1; d < shape.Length; d++) cols *= shape[d];
                layout = 2; a = cols; b = shape[0]; outShape = new[] { cols, shape[0] };
            }
            var dst = _acc.Allocate1D<global::ILGPU.Half>(n);
            try
            {
                if (t.DType == "F16" && layout == 0) await Upload(stream, dst.View, n * 2, ct);
                else
                {
                    var st = _staging!.View;
                    switch (t.DType)
                    {
                        case "F32":
                            {
                                var v = st.Cast<uint, float>().SubView(0, n); await Upload(stream, v, n * 4, ct); _fromF32 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, HV, int, int, int>(FromF32Impl); _fromF32((int)n, v, dst.View, layout, a, b);
                                if (tg.Store.KeepLowHalves)
                                {
                                    if (shape.Length == 1) { var keep = _acc.Allocate1D<float>(n); keep.View.CopyFrom(v); tg.Store.AddF32(tg.Name, keep); }   // vectors also kept as fp32 (SdWeights.F32)
                                    var lo = _acc.Allocate1D<global::ILGPU.Half>(n);
                                    _fromF32Lo ??= _acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, HV, int, int, int>(FromF32LoImpl);
                                    _fromF32Lo((int)n, v, lo.View, layout, a, b);
                                    tg.Store.Add(tg.Name + ".lo", lo, outShape);
                                }
                                break;
                            }
                        case "F16":
                            { var v = st.Cast<uint, global::ILGPU.Half>().SubView(0, n); await Upload(stream, v, n * 2, ct); _fromF16 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, HV, HV, int, int, int>(FromF16Impl); _fromF16((int)n, v, dst.View, layout, a, b); break; }
                        default:
                            { var v = st.Cast<uint, BFloat16>().SubView(0, n); await Upload(stream, v, n * 2, ct); _fromBf16 ??= _acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<BFloat16, Stride1D.Dense>, HV, int, int, int>(FromBf16Impl); _fromBf16((int)n, v, dst.View, layout, a, b); break; }
                    }
                }
            }
            catch { dst.Dispose(); throw; }
            // the next tensor overwrites the staging buffer: the conversion must have RUN (a flush is not enough on Wasm, whose dispatches wait for the worker pool)
            if (!(t.DType == "F16" && layout == 0)) await _acc.SynchronizeAsync();
            tg.Store.Add(tg.Name, dst, outShape);
            pos += t.DataLength;
            onBytes?.Invoke(pos);
        }
        await _acc.SynchronizeAsync();
    }

    private static async Task Upload<T>(Stream stream, ArrayView1D<T, Stride1D.Dense> dst, long bytes, CancellationToken ct) where T : unmanaged
    {
        // SpawnDev.ILGPU's stream copy: a JS-backed browser stream goes JS -> GPU (queue.writeBuffer) without the .NET heap; writeBuffer needs 4-byte multiples
        if (bytes % 4 == 0) { await dst.CopyFromStreamAsync(stream, cancellationToken: ct); return; }
        int es = System.Runtime.CompilerServices.Unsafe.SizeOf<T>();
        long count = bytes / es;
        var buf = new byte[Math.Min(bytes, 1 << 20)];
        var staging = new T[Math.Min(count, buf.Length / es)];
        for (long done = 0; done < count;)
        {
            int k = (int)Math.Min(staging.Length, count - done);
            await stream.ReadExactlyAsync(buf.AsMemory(0, k * es), ct);
            System.Runtime.InteropServices.MemoryMarshal.Cast<byte, T>(buf.AsSpan(0, k * es)).CopyTo(staging);
            dst.SubView(done, k).CopyFromCPU(k == staging.Length ? staging : staging[..k]);
            done += k;
        }
    }

    public void Dispose()
    {
        _staging?.Dispose(); _staging = null;
    }
}
