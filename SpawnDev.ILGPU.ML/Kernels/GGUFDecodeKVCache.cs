using System.Numerics;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>Storage precision for the GGUF decode K/V cache.</summary>
public enum KVCachePrecision
{
    /// <summary>16-bit <see cref="BFloat16"/> store: half the memory of fp32, up to 0.4% off a value. The default until 5.8.86; for a model whose keys or values pass 65,504.</summary>
    BF16,
    /// <summary>32-bit float store — exact (no storage rounding). What the regression test uses for its
    /// tight layout/RoPE/kv_offset gate (bf16 rounding would mask a subtle indexing bug there).</summary>
    F32,
    /// <summary>16-bit IEEE half store, the default: BF16's size at an eighth of its rounding error (11 bits of mantissa against 8), what llama.cpp stores. Its range ends at 65,504: larger values are
    /// stored as that, NaN stays NaN. MEASURED 2026-12-27 (GGUFKVDIST, ten models of 270M to 8B, 384 tokens each, CUDA): the chances of the next token are 19 to 95 times closer to fp32's than with BF16, another
    /// token came first 2 times in 2,570 (BF16: 12), the speed is the same, and the largest value of any store was 450.</summary>
    F16,
    /// <summary>8 bits, llama.cpp's q8_0: 32 values share a step, 8.5 bits a value, 53 % of fp16's memory, for long chats and for models with experts, which get the rest. Further from fp32 than fp16 (12 texts, 4 models: the chances of the next token 110 to 370 times as far, still far
    /// less than what the weights' own rounding moves). CUDA, OpenCL and WebGPU, for heads that fill blocks of 256 values; elsewhere, and where a model changes its scores before the softmax (Gemma 2), a store that is asked for it has 16 bits: <see cref="GGUFDecodeKVCache.Precision"/>.</summary>
    Q8,
}

/// <summary>
/// Per-layer K/V cache for GGUF autoregressive decode (gemma4 etc.).
///
/// Distinct from <see cref="QuantizedKVCache"/> (the ONNX-export TurboQuant path): this is a GGUF-native
/// incremental-decode cache. The big permanent store (sized to <c>maxSeqLen</c>) is the dominant KV-cache
/// consumer (the per-step repack scratch is sized to the live length, a small fraction of maxSeqLen). In the
/// default <see cref="KVCachePrecision.F16"/> mode it is kept in fp16 (<see cref="global::ILGPU.Half"/>),
/// HALF the VRAM of an f32 store; <see cref="KVCachePrecision.BF16"/> uses ILGPU's first-class <see cref="BFloat16"/> type, whose f32↔bf16
/// conversion is verified byte-identical across all 6 backends (this REPLACES an earlier manual
/// ushort+bit-shift version that the WebGL GLSL emitter mis-compiled). Attention always computes in f32: the
/// repack widens the store to f32, so <c>FusedAttention</c> and the executor are UNCHANGED regardless of
/// precision. <see cref="KVCachePrecision.F32"/> stores exactly (no rounding) — the regression suite uses it
/// to assert the layout/offset/RoPE equivalence at f32 tolerance, then asserts bf16 mode stays argmax-stable
/// within bf16 tolerance.
///
/// LAYOUT: head-major per layer — store[layer] holds K and V flat [kvHeads, maxSeq, hd]. The repack produces
/// contiguous f32 [kvHeads, len, hd] (store per-head stride is maxSeq*hd; the kernel wants len*hd). Per-layer
/// dims VARY in gemma4 (kvHeads 8 sliding / 1 global, hd 256 / 512).
///
/// POSITION OWNERSHIP: the cache is a dumb store — the CALLER (executor decode-intercept) owns the running
/// token position; per FusedAttention node it <see cref="Write"/>s the new K/V at [atToken, atToken+nTokens)
/// then reads <see cref="PackedK"/>/<see cref="PackedV"/> (f32) for the kernel. Prefill = first Write at 0.
/// </summary>
public sealed partial class GGUFDecodeKVCache : IDisposable, Pipelines.IPrefixRows
{
    // for a file (PrefixFile): the keys, then the values, of every block that has a store. A row is a token's [kvHeads, hd]
    private (int Layer, bool Key)[]? _arrays;
    private (int Layer, bool Key)[] Arrays => _arrays ??= Enumerable.Range(0, _layers.Length).Where(l => _layers[l].KvHeads > 0).SelectMany(l => ValuesAreKeys ? new[] { (l, true) } : new[] { (l, true), (l, false) }).ToArray();
    string Pipelines.IPrefixRows.ValueType => _precision.ToString();
    int[] Pipelines.IPrefixRows.RowBytes => Array.ConvertAll(Arrays, a => (int)BytesOf(_precision, RowValues(a.Layer)));
    Task Pipelines.IPrefixRows.ReadAsync(int array, int row, Memory<byte> into)
    {
        var (l, key) = Arrays[array]; var lc = _layers[l]; long at = (long)row * lc.KvHeads * lc.HeadDim;
        return _narrow?.ReadAsync(l, key, at, into) ?? Pipelines.PrefixFile.ReadAsync((key ? lc.Kf : lc.Vf)!.View, at, into);
    }
    void Pipelines.IPrefixRows.Write(int array, int row, ReadOnlySpan<byte> from)
    {
        var (l, key) = Arrays[array]; var lc = _layers[l]; long at = (long)row * lc.KvHeads * lc.HeadDim; MakeSure(row + (int)(from.Length / BytesOf(_precision, RowValues(l))));
        if (_narrow != null) _narrow.Write(l, key, at, from); else Pipelines.PrefixFile.Write((key ? lc.Kf : lc.Vf)!.View, at, from);
    }

    private readonly Accelerator _accelerator;
    private readonly int _maxSeqLen;
    private readonly KVCachePrecision _precision;
    private readonly bool _isCuda;

    private sealed class LayerCache
    {
        public int KvHeads;
        public int HeadDim;
        // the f32 store [maxSeq, kvHeads, hd]; null with a 16-bit one, which is in _narrow
        public MemoryBuffer1D<float, Stride1D.Dense>? Kf, Vf;
        public MemoryBuffer1D<float, Stride1D.Dense>? PackK;  // f32 repack scratch [kvHeads, len, hd], grow-only
        public MemoryBuffer1D<float, Stride1D.Dense>? PackV;
        public int PackCapacityTokens;
    }

    private readonly LayerCache[] _layers;
    private readonly List<IDisposable> _retired = new();

    /// <summary>For measurements: changes the rows of a block on their way into the store, on the host (values, head size), as a store of fewer bits would.</summary>
    internal Action<float[], int>? RowFilter { get; set; }
    /// <summary>16-bit stores outside of the browser: a step's K and V go into them in one launch; false: through a scratch buffer, in four operations (the A/B). Read when a cache is made. Env GGUF_KV_STRAIGHT=0.</summary>
    public static bool StraightToStores = Environment.GetEnvironmentVariable("GGUF_KV_STRAIGHT") != "0";
    /// <summary>Whether a 16-bit store needs its conversion scratch here (one layer's keys at full length): in a browser, elsewhere only without <see cref="StraightToStores"/>. For estimates, which know no device.</summary>
    internal static bool StagesSixteenBits => !StraightToStores || OperatingSystem.IsBrowser();
    private async Task<ArrayView1D<float, Stride1D.Dense>> FilteredAsync(ArrayView1D<float, Stride1D.Dense> rows, int headDim)
    {
        using var copy = _accelerator.Allocate1D<float>(rows.Length); await copy.View.CopyFromAsync(rows).ConfigureAwait(false); var values = await copy.View.CopyToHostAsync().ConfigureAwait(false); RowFilter!(values, headDim);
        await _accelerator.SynchronizeAsync().ConfigureAwait(false); foreach (var old in _filtered) old.Dispose(); _filtered.Clear();
        var changed = _accelerator.Allocate1D(values); _filtered.Add(changed); return changed.View;
    }
    private readonly List<IDisposable> _filtered = new();

    // The stores of a 16-bit type and the conversion scratch they share; null for fp32.
    private readonly INarrowStores? _narrow;
    private interface INarrowStores : IDisposable
    {
        long DeviceBytes { get; }
        void Allocate(int layer, long values, bool once);
        Task WriteAsync(int layer, ArrayView1D<float, Stride1D.Dense> k, ArrayView1D<float, Stride1D.Dense> v, long at, long count);
        Task WidenAsync(int layer, bool isKey, ArrayView1D<float, Stride1D.Dense> to);
        Tensor Wrap(int layer, bool isKey, int[] shape, string name);
        Task ReadAsync(int layer, bool isKey, long at, Memory<byte> into);
        void Write(int layer, bool isKey, long at, ReadOnlySpan<byte> from);
    }

    // On CUDA, OpenCL, CPU and Velocity one launch converts a step's K and V straight into the stores (2026-12-29: a token wrote them in two launches and two copies, each waiting for the one before, in every block).
    // Browsers: a CONTIGUOUS element-wise convert kernel (write-index == thread-index
    // — WebGL-safe, no Transform-Feedback scatter), then a queue/work-stream-ordered sync CopyFrom (via
    // CaptureSafeCopy) between the contiguous scratch and the maxSeq-strided store. (CopyFrom is now reliably
    // ordered against the convert kernel on every backend incl the Wasm worker pool — the race that once forced
    // CopyFromAsync here is fixed in SpawnDev.ILGPU.)
    // most: the largest value T holds. What is larger is stored as that, not as infinity, which one key would spread over the whole attention.
    private sealed class NarrowStores<T>(GGUFDecodeKVCache cache, TensorDataType type, float most) : INarrowStores where T : unmanaged, INumber<T>
    {
        private readonly MemoryBuffer1D<T, Stride1D.Dense>?[] _k = new MemoryBuffer1D<T, Stride1D.Dense>?[cache._layers.Length], _v = new MemoryBuffer1D<T, Stride1D.Dense>?[cache._layers.Length];
        private MemoryBuffer1D<T, Stride1D.Dense>? _scratch;
        private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, float>? _toNarrow;
        private Action<Index1D, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _toFloat;
        private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, float>? _bothToStores;
        private readonly bool _straight = StraightToStores && cache._accelerator.AcceleratorType is (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.CPU or AcceleratorType.Velocity);

        public long DeviceBytes => _k.Concat(_v).Distinct().Sum(b => b?.HeldBytes ?? 0) + (_scratch?.LengthInBytes ?? 0);
        public void Allocate(int layer, long values, bool once) { long row = cache.RowValues(layer); _k[layer] = cache.Store<T>(values, row); _v[layer] = once ? _k[layer] : cache.Store<T>(values, row); }
        public Task ReadAsync(int layer, bool isKey, long at, Memory<byte> into) => Pipelines.PrefixFile.ReadAsync((isKey ? _k : _v)[layer]!.View, at, into);
        public void Write(int layer, bool isKey, long at, ReadOnlySpan<byte> from) => Pipelines.PrefixFile.Write((isKey ? _k : _v)[layer]!.View, at, from);
        public Tensor Wrap(int layer, bool isKey, int[] shape, string name) => Tensor.FromLowP((isKey ? _k : _v)[layer]!.View, type, shape, name);

        // Converts into a CONTIGUOUS scratch (the kernel writes its OWN index: WebGL-safe), then one copy scratch → store. K and V share the scratch, so V waits for K's copy.
        public async Task WriteAsync(int layer, ArrayView1D<float, Stride1D.Dense> k, ArrayView1D<float, Stride1D.Dense> v, long at, long count)
        {
            if (_straight && _v[layer] != _k[layer])
            {
                (_bothToStores ??= cache._accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, float>(NarrowBothImpl<T>))(
                    (int)count, k.SubView(0, count), v.SubView(0, count), _k[layer]!.View.SubView(at, count), _v[layer]!.View.SubView(at, count), most);
                return;
            }
            _toNarrow ??= cache._accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, float>(NarrowImpl<T>);
            if (_straight) { _toNarrow((int)count, k.SubView(0, count), _k[layer]!.View.SubView(at, count), most); return; }     // the values are the keys: one store
            var scratch = Scratch();
            _toNarrow((int)count, k, scratch, most);
            await cache.CaptureSafeCopy(_k[layer]!.View.SubView(at, count), scratch.SubView(0, count)).ConfigureAwait(false);
            if (_v[layer] == _k[layer]) return;
            _toNarrow((int)count, v, scratch, most);
            await cache.CaptureSafeCopy(_v[layer]!.View.SubView(at, count), scratch.SubView(0, count)).ConfigureAwait(false);
        }

        // The first values of a store as fp32. Copies the live region → the scratch (a BUFFER copy: WebGL-safe), then converts. The convert KERNEL must NOT read the store directly: WebGL's sub-word kernel read of
        // the store mis-addresses (the ILGPU limitation this whole fallback exists for). BOTH views are the LIVE region: with the pack's whole capacity here, the kernel's guard on dst.Length let the
        // padded threads of an auto-grouped launch read src out of bounds once the pack had grown.
        public async Task WidenAsync(int layer, bool isKey, ArrayView1D<float, Stride1D.Dense> to)
        {
            var scratch = Scratch().SubView(0, to.Length);
            await cache.CaptureSafeCopy(scratch, (isKey ? _k : _v)[layer]!.View.SubView(0, to.Length)).ConfigureAwait(false);
            _toFloat ??= cache._accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(WidenImpl<T>);
            _toFloat((int)to.Length, scratch, to);
        }

        /// <summary>
        /// The contiguous conversion scratch: allocated ONCE, at full size, and SHARED by every layer.
        /// </summary>
        /// <remarks>
        /// It used to be per-layer and grow-only (64 tokens, doubling). That produced wrong tokens on WebGL,
        /// and the growth was the trigger - ISOLATED by disabling each growth independently:
        ///
        ///   pack growth OFF, scratch growth ON  -> still fails, same step
        ///   pack growth ON,  scratch growth OFF -> PASSES
        ///
        /// So this buffer, not the pack, is what `GGUFDecodeKVCache_BF16_AcrossPackGrowth_MatchesFullRecompute`
        /// was catching - the test name and the earlier "the pack CAPACITY is leaking into the result" reading
        /// both blamed the wrong buffer. (The pack's capacity genuinely does differ from its live length, and
        /// pinning it changed nothing.)
        ///
        /// WHY resizing breaks it: this is the one 16-bit buffer a kernel reads directly, and sub-word access
        /// is exactly where the WebGL backend is weak - the whole reason this scratch exists is that the kernel
        /// cannot read the STORE (see WidenAsync). Reallocating it at a different length changes the
        /// backing texture's layout, and the copy into it then mis-addresses. Never resizing it removes the
        /// class of bug rather than dodging one instance.
        ///
        /// Allocating once at maxSeqLen also uses LESS memory than the grow-only version it replaces, not more:
        /// the old one was PER LAYER, so at long context it converged on nLayers full-size buffers. This is one.
        /// It is safe to share because the scratch is transient within a single PackedAsync call - layers run
        /// sequentially, and K then V within a layer, which is the same ordering the per-layer buffer already
        /// relied on when K and V shared it.
        /// </remarks>
        private ArrayView1D<T, Stride1D.Dense> Scratch() => (_scratch ??= cache._accelerator.Allocate1D<T>(cache._layers.Max(l => (long)l.KvHeads * cache._maxSeqLen * l.HeadDim))).View;

        public void Dispose() { foreach (var b in _k.Concat(_v).Distinct()) b?.Dispose(); _scratch?.Dispose(); }
    }

    /// <summary>Max tokens the cache can hold.</summary>
    public int MaxSeqLen => _maxSeqLen;

    /// <summary>Number of attention layers.</summary>
    public int NumLayers => _layers.Length;

    /// <summary>The storage precision this cache was allocated with.</summary>
    public KVCachePrecision Precision => _precision;

    /// <summary>Bytes this cache holds on the device: the K / V stores at <see cref="MaxSeqLen"/> (one that <see cref="Grows"/>: as far as it has grown), the repack scratch, the 16-bit conversion scratch and replaced buffers a queued dispatch may still read.</summary>
    public long DeviceBytes
    {
        get
        {
            long n = 0;
            foreach (var lc in _layers)
                n += (lc.Kf?.HeldBytes ?? 0) + (ValuesAreKeys ? 0 : lc.Vf?.HeldBytes ?? 0)
                   + (lc.PackK?.LengthInBytes ?? 0) + (lc.PackV?.LengthInBytes ?? 0);
            n += _narrow?.DeviceBytes ?? 0;
            foreach (var r in _retired) if (r is MemoryBuffer mb && !mb.IsDisposed) n += mb.LengthInBytes;
            return n;
        }
    }

    /// <summary>
    /// Allocate the cache. <paramref name="kvHeadsPerLayer"/> / <paramref name="headDimPerLayer"/> are the
    /// per-layer attention geometry (gemma4 interleaves sliding/global with different values).
    /// A block with 0 KV heads (short conv, Gated DeltaNet) gets no store, and using it throws; <see cref="GGUF.GGUFGraphBuilder.GetKvCacheGeometry"/>
    /// makes both arrays from a model, and <see cref="ForModel"/> the whole store. <paramref name="precision"/> defaults to fp16 (half the memory of fp32).
    /// <paramref name="valuesAreKeys"/>: the model's keys hold its values (<see cref="GGUF.GGUFGraphBuilder.ValuesAreKeys"/>), so one store serves for both.
    /// <paramref name="firstTokens"/>: on CUDA the store begins with memory for so many tokens and takes more as the context grows (<see cref="Grow"/>); 0, or where that is not possible (<see cref="CanGrow"/>): all of it at once.
    /// </summary>
    public GGUFDecodeKVCache(Accelerator accelerator, int[] kvHeadsPerLayer, int[] headDimPerLayer,
        int maxSeqLen = 4096, KVCachePrecision precision = KVCachePrecision.F16, bool valuesAreKeys = false, int firstTokens = 0)
    {
        ValuesAreKeys = valuesAreKeys; _firstTokens = firstTokens > 0 && firstTokens < maxSeqLen && CanGrow(accelerator) ? firstTokens : 0;
        if (kvHeadsPerLayer.Length != headDimPerLayer.Length)
            throw new ArgumentException("kvHeadsPerLayer and headDimPerLayer must have the same length (one per layer).");
        _accelerator = accelerator;
        _maxSeqLen = maxSeqLen;
        _precision = precision = precision == KVCachePrecision.Q8 && !EightBitsFit(accelerator, kvHeadsPerLayer, headDimPerLayer) ? KVCachePrecision.F16 : precision;
        _isCuda = accelerator.AcceleratorType == AcceleratorType.Cuda;
        _layers = new LayerCache[kvHeadsPerLayer.Length];
        _narrow = precision switch
        {
            KVCachePrecision.BF16 => new NarrowStores<BFloat16>(this, TensorDataType.BFloat16, float.MaxValue),
            KVCachePrecision.F16 => new NarrowStores<global::ILGPU.Half>(this, TensorDataType.Float16, 65504f),
            KVCachePrecision.Q8 => new EightBitStores(this),
            _ => null,
        };
        for (int i = 0; i < _layers.Length; i++)
        {
            int kvHeads = kvHeadsPerLayer[i], hd = headDimPerLayer[i];
            long elems = (long)kvHeads * maxSeqLen * hd;
            var lc = new LayerCache { KvHeads = kvHeads, HeadDim = hd };
            _layers[i] = lc;
            if (kvHeads == 0) continue;   // a block without attention keeps no K/V: nothing to allocate
            if (_narrow != null) _narrow.Allocate(i, elems, valuesAreKeys);   // half the f32 footprint
            else
            {
                lc.Kf = Store<float>(elems, RowValues(i));
                lc.Vf = valuesAreKeys ? lc.Kf : Store<float>(elems, RowValues(i));
            }
        }
        _mapped = MappedNow();
    }

    /// <summary>The store a model needs for contexts of <paramref name="maxSeqLen"/> tokens.</summary>
    public static GGUFDecodeKVCache ForModel(Accelerator accelerator, GGUF.GGUFModel model, int maxSeqLen = 4096, KVCachePrecision precision = KVCachePrecision.F16, int firstTokens = 0)
    {
        var (heads, widths) = GGUF.GGUFGraphBuilder.GetKvCacheGeometry(model); if (precision == KVCachePrecision.Q8 && GGUF.GgufKindRules.ChangesScores(model)) precision = KVCachePrecision.F16; return new(accelerator, heads, widths, maxSeqLen, precision, GGUF.GGUFGraphBuilder.ValuesAreKeys(model), firstTokens);
    }

    // ── a store that grows (CUDA): the addresses of the full length from the start, memory behind them as far as the context goes. Views, kernels and recorded steps keep what they have. ──

    /// <summary>What the device gives at least at once (2 MB on every card so far), and the most that comes in one piece: memory goes back in whole pieces.</summary>
    internal const long GrowsBy = 2L << 20, LargestPiece = 8L << 20;
    /// <summary>Rows kept behind the last one asked for, so that no kernel that reads a little further meets an address without memory, which would end the whole accelerator. Tests set 0.</summary>
    internal static int RowsBehind { get; set; } = 256;
    private sealed record Growing(long RowBytes, long Bytes, Func<long> Mapped, Action<long> Grow, Func<long, long> Shrink);
    private readonly List<Growing> _growing = new(); private readonly int _firstTokens; private int _mapped;

    private long RowValues(int layer) => (long)_layers[layer].KvHeads * _layers[layer].HeadDim;
    // values: elements of T of the whole store, row: of a token
    private MemoryBuffer1D<T, Stride1D.Dense> Store<T>(long values, long row) where T : unmanaged
    {
        int size = System.Runtime.CompilerServices.Unsafe.SizeOf<T>(); if (_firstTokens == 0 || values * size <= GrowsBy) return _accelerator.Allocate1D<T>(values);
        var buffer = ((CudaAccelerator)_accelerator).AllocateGrowing1D<T>(values, _firstTokens * row, LargestPiece); _growing.Add(new(row * size, values * size, () => buffer.HeldBytes, bytes => buffer.Grow(bytes / size), bytes => buffer.Shrink(bytes / size)));
        return buffer;
    }
    private int MappedNow() { long rows = _growing.Count == 0 ? _maxSeqLen : _growing.Min(g => g.Mapped() / g.RowBytes); return rows >= _maxSeqLen ? _maxSeqLen : (int)Math.Max(0, rows - RowsBehind); }
    private long BytesFor(Growing g, int tokens) => Math.Min(g.Bytes, Math.Min((long)_maxSeqLen, (long)tokens + RowsBehind) * g.RowBytes);
    // A net under every write. Who writes has asked for room already (InferenceSession.RoomForAsync); what nobody asked for is missing in the account with the experts' pool, so it is counted and said once.
    private void MakeSure(int tokens)
    {
        if (tokens <= _mapped) return;
        if (GrownUnasked++ == 0) Console.WriteLine($"[K/V store] a write of token {tokens - 1:N0} had to take memory that nobody asked for (there was room for {_mapped:N0})");
        Grow(tokens);
    }
    /// <summary>How often a write had to take memory itself: 0, or a place that writes rows does not ask for room (tests).</summary>
    internal int GrownUnasked { get; private set; }

    /// <summary>Whether the store takes its memory as it grows. False: all of it is there (other backends, drivers without CUDA's virtual memory, small stores).</summary>
    internal bool Grows => _growing.Count > 0;
    /// <summary>Whether stores on this accelerator can begin small: CUDA, with a driver and a card that have its virtual memory.</summary>
    internal static bool CanGrow(Accelerator accelerator) => accelerator is CudaAccelerator && accelerator.SupportsGrowingBuffers();
    /// <summary>How many tokens may be written and read now: <see cref="RowsBehind"/> fewer than there is memory for, all of <see cref="MaxSeqLen"/> where that has memory. What lies behind has addresses only, and a kernel that touches it ends the accelerator.</summary>
    internal int MappedTokens => _mapped;
    /// <summary>The device memory that <see cref="Grow"/> would take for the first <paramref name="tokens"/> tokens; 0: it is there.</summary>
    internal long BytesToGrow(int tokens)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThan(tokens, _maxSeqLen);
        return _growing.Sum(g => Math.Max(0, (BytesFor(g, tokens) + GrowsBy - 1) / GrowsBy * GrowsBy - g.Mapped()));
    }
    /// <summary>The same, and below 0 what <see cref="Shrink"/> to so many would about give back.</summary>
    internal long BytesMoreFor(int tokens) => _growing.Sum(g => (BytesFor(g, tokens) + GrowsBy - 1) / GrowsBy * GrowsBy - g.Mapped());
    /// <summary>
    /// Makes sure that there is memory for the first <paramref name="tokens"/> tokens. Nothing is copied, nothing waits, and what was recorded stays valid. Whoever has to make room for it asks <see cref="BytesToGrow"/> first.
    /// Throws when the device has no room: what is stored stays, and it can be called again.
    /// </summary>
    internal void Grow(int tokens)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThan(tokens, _maxSeqLen);
        try { foreach (var g in _growing) g.Grow(BytesFor(g, tokens)); } finally { _mapped = MappedNow(); }
    }
    /// <summary>
    /// Gives back the memory behind the first <paramref name="tokens"/> tokens, as far as it is whole pieces, and returns the bytes. Waits for the device. Nothing that was recorded for more tokens may run afterwards without <see cref="Grow"/>.
    /// </summary>
    internal long Shrink(int tokens)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(tokens); long given = 0;
        try { foreach (var g in _growing) given += g.Shrink(BytesFor(g, tokens)); } finally { _mapped = MappedNow(); }
        return given;
    }

    /// <summary>One store holds keys and values: what is written as values is taken to be the keys and is not stored again.</summary>
    public bool ValuesAreKeys { get; }

    // CUDA: a stream-ordered device-to-device enqueue (cuMemcpyAsync on DefaultStream, NO host
    // SynchronizeStream). This is (a) CUDA-graph-CAPTURE-safe — a synchronize is illegal during
    // cuStreamBeginCapture, and this records as a graph memcpy node instead — and (b) faster than
    // CopyFromAsync in normal decode: on CUDA the whole forward runs on ONE stream, so stream ordering
    // already guarantees the consumer kernel reads after this copy, making the per-copy sync that
    // CopyFromAsync adds pure overhead. Browser/other backends KEEP CopyFromAsync — their worker/queue
    // model needs its explicit ordering (a sync CopyFrom silently races on the Wasm worker pool; see the
    // bf16 note above). DefaultStream is the capture stream during capture (via Accelerator.WithDefaultStream).
    private Task CaptureSafeCopy<T>(ArrayView1D<T, Stride1D.Dense> dst, ArrayView1D<T, Stride1D.Dense> src)
        where T : unmanaged
    {
        if (_isCuda) { dst.CopyFrom(_accelerator.DefaultStream, src); return Task.CompletedTask; }
        // Every other backend: a sync CopyFrom is queue/work-stream-ordered — the consumer kernel reads it AFTER
        // the copy, no race. (The Wasm worker-pool race that once forced an awaited CopyFromAsync here is fixed in
        // SpawnDev.ILGPU; CopyFrom is now reliably ordered on all 6 backends, native CopyBufferToBuffer on WebGPU /
        // TF on WebGL.) So we drop the awaited per-copy GPU round-trip the browser pays dearly for — 2×nLayers per
        // decode token on WebGPU AND Wasm. CUDA keeps the explicit DefaultStream form for graph-capture safety.
        dst.CopyFrom(src);
        return Task.CompletedTask;
    }

    /// <summary>
    /// Write this step's K and V for one layer into the store at [atToken, atToken+nTokens).
    /// <paramref name="k"/>/<paramref name="v"/> are the post-transpose head-major f32 slices the graph
    /// produced: flat [kvHeads, nTokens, hd]. Decode step: nTokens=1. Prefill: nTokens=prompt length, atToken=0.
    /// </summary>
    public async Task WriteAsync(int layer, ArrayView1D<float, Stride1D.Dense> k, ArrayView1D<float, Stride1D.Dense> v, int atToken, int nTokens)
    {
        var lc = Layer(layer);
        if (atToken + nTokens > _maxSeqLen)
            throw new InvalidOperationException($"GGUFDecodeKVCache overflow: {atToken}+{nTokens} > {_maxSeqLen}. Increase maxSeqLen or add a sliding window.");
        MakeSure(atToken + nTokens);
        int hd = lc.HeadDim, kvHeads = lc.KvHeads;
        // SEQ-MAJOR store [maxSeq, kvHeads, hd]: the per-step K/V arrive seq-major [nTokens, kvHeads, hd] (the graph
        // dropped the K/V pre-attention transpose, step 3), so each writes as ONE CONTIGUOUS run at row atToken — no
        // per-head strided copy. (CaptureSafeCopy = CopyFromAsync orders the copy against the producing kernel on the
        // Wasm worker pool — a sync CopyFrom of a node output silently races there.)
        long dstOff = (long)atToken * kvHeads * hd;
        long count = (long)nTokens * kvHeads * hd;
        if (RowFilter != null)
        {
            // one after the other: the second waits until the first is in the store
            k = await FilteredAsync(k.SubView(0, count), hd).ConfigureAwait(false); if (!ValuesAreKeys) { var v0 = v; var kept = _filtered[0]; _filtered.Clear(); v = await FilteredAsync(v0.SubView(0, count), hd).ConfigureAwait(false); _filtered.Add(kept); } else v = k;
        }
        if (_narrow != null) await _narrow.WriteAsync(layer, k, v, dstOff, count).ConfigureAwait(false);
        else
        {
            // F32: one contiguous CopyFromAsync each (k/v are graph node OUTPUTS; the async copy orders against
            // their producing kernel on Wasm — a sync CopyFrom of a node output silently races there).
            await Task.WhenAll(
                CaptureSafeCopy(lc.Kf!.View.SubView(dstOff, count), k.SubView(0, count)),
                ValuesAreKeys ? Task.CompletedTask : CaptureSafeCopy(lc.Vf!.View.SubView(dstOff, count), v.SubView(0, count))).ConfigureAwait(false);
        }
    }

    /// <summary>Repack the first <paramref name="totalLen"/> tokens of one layer into a CONTIGUOUS f32
    /// [kvHeads, totalLen, hd] buffer (store → f32), for FusedAttention. Grow-only scratch.</summary>
    public Task<ArrayView1D<float, Stride1D.Dense>> PackedKAsync(int layer, int totalLen) => PackedAsync(layer, totalLen, isKey: true);
    /// <summary>Repack the first <paramref name="totalLen"/> tokens' V into contiguous f32 [kvHeads, totalLen, hd].</summary>
    public Task<ArrayView1D<float, Stride1D.Dense>> PackedVAsync(int layer, int totalLen) => PackedAsync(layer, totalLen, isKey: false);

    private async Task<ArrayView1D<float, Stride1D.Dense>> PackedAsync(int layer, int totalLen, bool isKey)
    {
        var lc = Layer(layer);
        int hd = lc.HeadDim, kvHeads = lc.KvHeads;
        EnsurePackCapacity(lc, totalLen);
        var pack = (isKey ? lc.PackK : lc.PackV)!.View;
        // SEQ-MAJOR store [maxSeq, kvHeads, hd]: the live first-totalLen region is CONTIGUOUS [totalLen, kvHeads, hd]
        // at offset 0 — no per-head strided gather. The pack/Tensor the caller wraps is therefore seq-major too
        // (the WebGL+bf16 fallback passes seq_major_kv so FusedAttention reads it seq-major).
        long live = (long)kvHeads * totalLen * hd;
        if (_narrow != null) await _narrow.WidenAsync(layer, isKey, pack.SubView(0, live)).ConfigureAwait(false);     // the live region is contiguous (seq-major)
        else
        {
            // F32: one contiguous CopyFromAsync of the live region (this branch only fires if a non-WebGL caller
            // asks for a packed copy; WebGL+f32 reads the seq-major store strided directly).
            var store = (isKey ? lc.Kf : lc.Vf)!.View;
            await CaptureSafeCopy(pack.SubView(0, live), store.SubView(0, live)).ConfigureAwait(false);
        }
        return pack.SubView(0, live);
    }

    private void EnsurePackCapacity(LayerCache lc, int tokens)
    {
        if (lc.PackK != null && tokens <= lc.PackCapacityTokens) return;
        int cap = Math.Max(tokens, lc.PackCapacityTokens == 0 ? Math.Min(64, _maxSeqLen) : lc.PackCapacityTokens * 2);
        cap = Math.Min(cap, _maxSeqLen);
        long elems = (long)lc.KvHeads * cap * lc.HeadDim;
        if (lc.PackK != null) { _retired.Add(lc.PackK); _retired.Add(lc.PackV!); }
        lc.PackK = _accelerator.Allocate1D<float>(elems);
        lc.PackV = _accelerator.Allocate1D<float>(elems);
        lc.PackCapacityTokens = cap;
    }

    // ── contiguous element-wise converts: one store per thread at its OWN index (WebGL-safe). The strided
    //    store↔scratch moves are CopyFrom (also WebGL-safe). ILGPU's conversions round to the nearest, halves to the even one. ──
    private static void NarrowImpl<T>(Index1D idx, ArrayView1D<float, Stride1D.Dense> src, ArrayView1D<T, Stride1D.Dense> dst, float most) where T : unmanaged, INumber<T>
    {
        if (idx >= dst.Length) return;
        float v = src[idx];
        if (v > most) v = most;             // written so that NaN passes
        if (v < -most) v = -most;
        dst[idx] = PrecisionConvert.ConvertFromSingle<T>(v);
    }

    private static void NarrowBothImpl<T>(Index1D idx, ArrayView1D<float, Stride1D.Dense> k, ArrayView1D<float, Stride1D.Dense> v, ArrayView1D<T, Stride1D.Dense> kTo, ArrayView1D<T, Stride1D.Dense> vTo, float most)
        where T : unmanaged, INumber<T>
    {
        NarrowImpl(idx, k, kTo, most); NarrowImpl(idx, v, vTo, most);
    }

    private static void WidenImpl<T>(Index1D idx, ArrayView1D<T, Stride1D.Dense> src, ArrayView1D<float, Stride1D.Dense> dst) where T : unmanaged, INumber<T>
    {
        // Guard BOTH views. An auto-grouped launch rounds the thread count up to the group size, so idx runs
        // past the extent; guarding only the destination silently permits an out-of-bounds READ whenever the
        // destination is longer than the source - which is the normal state of a GROW-ONLY buffer, and was the
        // across-pack-growth corruption. A guard that is only correct while two lengths happen to be equal is
        // not a guard.
        if (idx >= src.Length || idx >= dst.Length) return;
        dst[idx] = PrecisionConvert.ConvertToSingle(src[idx]);
    }

    private LayerCache Layer(int layer) => _layers[layer] is { KvHeads: > 0 } lc ? lc
        : throw new InvalidOperationException($"GGUFDecodeKVCache: block {layer} was declared without attention (0 KV heads), so it has no K/V store.");

    /// <summary>Per-layer kvHeads (for the FusedAttention attrs at read time).</summary>
    public int KvHeads(int layer) => _layers[layer].KvHeads;
    /// <summary>Per-layer head_dim.</summary>
    public int HeadDim(int layer) => _layers[layer].HeadDim;

    /// <summary>Wrap one layer's K (or V) store as a Tensor for the strided FusedAttention decode path: the FULL
    /// <c>[1, kvHeads, maxSeq, hd]</c> store (bf16 or fp16 via <see cref="Tensor.FromLowP{T}"/>, or f32), read DIRECTLY by
    /// <c>FusedAttention.ForwardStrided</c> with a per-head element stride of <c>maxSeq*hd</c> (derived from this
    /// shape) — NO per-token repack/bf16→f32-widen. The caller passes the LIVE history length via the node's
    /// <c>kv_seq_len</c> attr (the store is maxSeq-padded; only the first <c>kv_seq_len</c> tokens are attended).</summary>
    public Tensor StoreK(int layer, string name) => StoreTensor(layer, isKey: true, name);
    /// <summary>V counterpart of <see cref="StoreK"/>.</summary>
    public Tensor StoreV(int layer, string name) => StoreTensor(layer, isKey: false, name);

    private Tensor StoreTensor(int layer, bool isKey, string name)
    {
        var lc = Layer(layer);
        // SEQ-MAJOR store [1, maxSeq, kvHeads, hd] (step 3): FusedAttention reads it with seqMajorKV (kvHead offset
        // hd, per-token stride kvHeads*hd) and IGNORES the p[10] kvRowStride. Shape kept truthful for the operator.
        var shape = new[] { 1, _maxSeqLen, lc.KvHeads, lc.HeadDim };
        return _narrow?.Wrap(layer, isKey, shape, name) ?? new Tensor((isKey ? lc.Kf : lc.Vf)!.View, shape, name);
    }

    /// <summary>Release all GPU buffers.</summary>
    public void Dispose()
    {
        foreach (var lc in _layers)
        {
            lc.Kf?.Dispose(); if (!ValuesAreKeys) lc.Vf?.Dispose();
            lc.PackK?.Dispose(); lc.PackV?.Dispose();
        }
        _narrow?.Dispose();
        foreach (var r in _retired.Concat(_filtered)) r.Dispose();
        _retired.Clear(); _filtered.Clear();
    }
}
