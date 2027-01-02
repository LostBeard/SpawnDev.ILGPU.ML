using ILGPU;

namespace SpawnDev.ILGPU.ML.GGUF;

/// <summary>
/// Parsed GGUF model. Contains metadata (architecture, hyperparameters, tokenizer)
/// and tensor descriptors that reference into the raw data blob.
/// </summary>
public class GGUFModel
{
    public uint Version { get; set; }
    public Dictionary<string, object> Metadata { get; set; } = new();

    /// <summary>For models that go through some of their blocks several times (Dory 2.0): how often, from 1 to the number the model was trained with. Fewer passes are faster and need less memory, more give better answers.
    /// Null = as the file says. Set it before the model is loaded: the graph and the caches are made for it.</summary>
    public int? Passes { get; set; }

    /// <summary>For a draft model (gemma4-assistant): the model it drafts for, whose keys and values it reads. Set before it is loaded.</summary>
    internal GGUFModel? DraftsFor { get; set; }

    /// <summary>The model's graph also gives the hidden rows its logits are made of: what a draft model starts from. Set before it is loaded.</summary>
    internal bool GivesHidden { get; set; }

    /// <summary>Whoever loads the model makes a K/V store that grows with the chat, so its experts may have the memory of the later rows until then (<see cref="Kernels.ExpertStore.LendsToChat"/>). Set before it is loaded. Without it the load leaves
    /// room for a whole store, as a caller needs who makes one.</summary>
    internal bool StoreGrows { get; set; }

    /// <summary>Sets <see cref="Passes"/> when a number is given, and refuses one for a model without looped blocks.</summary>
    internal void ChoosePasses(int? passes)
    {
        if (passes != null) Passes = GGUFGraphBuilder.IsDory(Architecture) ? passes : throw new NotSupportedException($"{Architecture}: the number of passes can be chosen for Dory 2.0 (dory2) only");
    }

    public GGUFTensorInfo[] Tensors { get; set; } = Array.Empty<GGUFTensorInfo>();
    public uint Alignment { get; set; } = 32;
    public long DataStartOffset { get; set; }
    public byte[] RawData { get; set; } = Array.Empty<byte>();

    /// <summary>How many files this header was read from: more than 1 for a split model parsed from a <see cref="GGUFSplitStream"/>.</summary>
    public int FileCount { get; internal set; } = 1;

    /// <summary>Throws when this is the header of one file of a split model: its tensors are only part of the weights.</summary>
    internal void RequireAllFiles()
    {
        long count = GetMetadataInt("split.count", 1);
        if (count > FileCount)
            throw new InvalidDataException($"This GGUF is file {GetMetadataInt("split.no", 0) + 1} of {count} of a split model. Load it by path "
                + "(CreateFromGGUFFileAsync finds the other files next to it) or combine its files with GGUFSplitStream.Create / OpenAsync.");
    }

    /// <summary>
    /// Streaming-load source. When set (and <see cref="RawData"/> is empty), small F32/F16 tensors are read
    /// on demand by seeking this stream instead of indexing a multi-GB in-memory <see cref="RawData"/> byte[]
    /// (which caps at ~2 GB and can't hold a 7 GB model). Quantized weights are NOT read through here — they
    /// stream straight to GPU byte buffers via their offset/size descriptors. Must be seekable. NOTE: the
    /// F32/F16 reads below are SYNCHRONOUS — fine for a desktop FileStream; a browser async-only stream needs
    /// the small tensors pre-loaded async first (paired with the hub streaming-source work).
    /// </summary>
    public Stream? SourceStream { get => _sourceStream; set { if (value != null) RequireTensorsWithin(value); _sourceStream = value; } }
    private Stream? _sourceStream;

    /// <summary>Every tensor lies inside the file, and all together are not many times as large: memory is taken for what the header says of them.</summary>
    internal void RequireTensorsWithin(Stream file)
    {
        long length; try { length = file.Length; } catch (NotSupportedException) { return; }
        RequireTensorsWithin(length);
    }

    /// <inheritdoc cref="RequireTensorsWithin(Stream)"/>
    internal void RequireTensorsWithin(long length)
    {
        long all = 0;
        foreach (var t in Tensors)
        {
            if (!IsPlain(t.Type) && !IsQuantized(t.Type)) continue;         // a type of the future: its size is not known, and nothing reads it
            long size = GGMLTypes.TypeSize(t.Type, GetTensorElementCount(t)), at = GetTensorDataOffset(t);
            if (at > length - size) throw new InvalidDataException($"GGUF: tensor '{t.Name}' has {size:N0} bytes from {at:N0} on, and the file ends at {length:N0}");
            if ((all += size) > 4 * length) throw new InvalidDataException("GGUF: the tensors are the same bytes over and over");
        }
    }

    internal static bool IsPlain(GGMLType type) => type is GGMLType.F32 or GGMLType.F16 or GGMLType.BF16 or GGMLType.F64 or GGMLType.I8 or GGMLType.I16 or GGMLType.I32 or GGMLType.I64;

    /// <summary>Async-load region cache, keyed by absolute byte offset. <see cref="HydrateNonQuantizedAsync"/>
    /// pre-reads every non-quantized tensor's data region into this so the SYNCHRONOUS <see cref="SourceBytes"/>
    /// path (BuildGraph's small-tensor dequant) is served from memory and never touches an async-only browser
    /// stream. Null on the desktop/in-memory paths (no hydration needed).</summary>
    private Dictionary<long, byte[]>? _regionCache;

    /// <summary>Get a byte window for a tensor region: a zero-copy view into RawData (byte[] path) or a freshly
    /// read slice from <see cref="SourceStream"/> (streaming path). Returns the backing array + the base index.</summary>
    private (byte[] bytes, int baseIdx) SourceBytes(long absOffset, int byteCount)
    {
        // Pre-hydrated region (browser async-load): serve the sync path from memory, never the async-only stream.
        if (_regionCache != null && _regionCache.TryGetValue(absOffset, out var hit) && hit.Length >= byteCount)
            return (hit, 0);
        if (SourceStream == null) return (RawData, (int)absOffset);
        var buf = new byte[byteCount];
        ReadSource(absOffset, buf);
        return (buf, 0);
    }

    /// <summary>Fill <paramref name="dst"/> from absolute offset <paramref name="offset"/> of the source. Over files this is a positional
    /// read (no shared seek position): any number may run at once. Over any other stream it seeks: one at a time.</summary>
    internal void ReadSource(long offset, Span<byte> dst)
    {
        if (SourceStream == null) { RawData.AsSpan(checked((int)offset), dst.Length).CopyTo(dst); return; }
        var file = FileAt(ref offset);
        if (file == null) SourceStream.Seek(offset, SeekOrigin.Begin);
        while (dst.Length > 0)
        {
            int n = file != null ? RandomAccess.Read(file, dst, offset) : SourceStream.Read(dst);
            if (n == 0) throw new EndOfStreamException($"GGUF stream ended {dst.Length} bytes short at offset {offset}.");
            offset += n; dst = dst[n..];
        }
    }

    /// <summary>Async twin of <see cref="ReadSource"/>: browser streams are async-only.</summary>
    internal async ValueTask ReadSourceAsync(long offset, Memory<byte> dst, CancellationToken ct = default)
    {
        if (SourceStream == null) { RawData.AsMemory(checked((int)offset), dst.Length).CopyTo(dst); return; }
        var file = FileAt(ref offset);
        if (file == null) SourceStream.Seek(offset, SeekOrigin.Begin);
        while (dst.Length > 0)
        {
            int n = file != null ? await RandomAccess.ReadAsync(file, dst, offset, ct).ConfigureAwait(false) : await SourceStream.ReadAsync(dst, ct).ConfigureAwait(false);
            if (n == 0) throw new EndOfStreamException($"GGUF stream ended {dst.Length} bytes short at offset {offset}.");
            offset += n; dst = dst[n..];
        }
    }

    /// <summary>The file behind the source at <paramref name="offset"/> (which becomes the offset in that file), or null when the source is not
    /// made of files.</summary>
    private Microsoft.Win32.SafeHandles.SafeFileHandle? FileAt(ref long offset) => FileStreamAt(ref offset)?.SafeFileHandle;

    private FileStream? FileStreamAt(ref long offset)
    {
        if (SourceStream is FileStream one) return one;
        if (SourceStream is GGUFSplitStream split)
        {
            var (part, partOffset, _) = split.Locate(offset);
            if (part >= 0 && split.Parts[part] is FileStream f) { offset = partOffset; return f; }
        }
        return null;
    }

    /// <summary>True when reads at different offsets may run at the same time (memory or files).</summary>
    internal bool ConcurrentReads => SourceStream is null or FileStream || SourceStream is GGUFSplitStream split && split.Parts.All(p => p is FileStream);

    /// <summary>
    /// The raw bytes of tensor <paramref name="name"/> as a stream: position 0 is the tensor's first byte, its length the
    /// tensor's size, whichever file of a split model holds it. The model's source must stay open while it is read. Over
    /// files, streams of different tensors may be read at the same time; over any other source one read at a time.
    /// </summary>
    public Stream OpenTensorStream(string name)
    {
        var t = Array.Find(Tensors, x => x.Name == name) ?? throw new KeyNotFoundException($"The GGUF model has no tensor '{name}'.");
        return GGUFTensorStream.Create(this, GetTensorDataOffset(t), GGMLTypes.TypeSize(t.Type, GetTensorElementCount(t)));
    }

    /// <summary>Async twin of <see cref="SourceBytes"/> for browser streams (TorrentReadStream etc. are
    /// async-only). In-memory path completes synchronously; streaming path awaits ReadAsync.</summary>
    private async Task<(byte[] bytes, int baseIdx)> SourceBytesAsync(long absOffset, int byteCount)
    {
        if (SourceStream == null) return (RawData, (int)absOffset);
        var buf = new byte[byteCount];
        await ReadSourceAsync(absOffset, buf).ConfigureAwait(false);
        return (buf, 0);
    }

    /// <summary>Async-prefetch every NON-quantized tensor's data region into <see cref="_regionCache"/> so the
    /// synchronous BuildGraph dequant path (<see cref="GetTensorFloat32"/> → <see cref="SourceBytes"/>) works
    /// over an async-only browser stream (TorrentReadStream/OPFS). Quantized weights are NOT hydrated — they
    /// stream straight to GPU byte buffers later — so the cache holds only a quantized model's small tensors
    /// (norms/biases), bounded memory. No-op on the in-memory path. Call once after setting
    /// <see cref="SourceStream"/>, before BuildGraph.</summary>
    public async Task HydrateNonQuantizedAsync(CancellationToken ct = default)
    {
        if (SourceStream == null) return;
        _regionCache ??= new Dictionary<long, byte[]>();
        // ⚠️ THE COMMENT ABOVE IS AN ASSUMPTION ("only small tensors, bounded memory") AND THIS MEASURES
        // IT. Hydration is the bulk of the "parse" stage - 2.2s of a 4.5s warm load for Qwen3-1.7B Q8_0,
        // MEASURED 2026-09-15 - and it reads into byte[], i.e. through the single-threaded WASM managed
        // heap. Two very different causes produce that number and they need opposite fixes: a FEW LARGE
        // non-quantized tensors (heap/bandwidth bound) or MANY SMALL seek+reads (OPFS latency bound -
        // small reads measured 84 MB/s against 985 MB/s at size). Counting both settles it.
        var _hydT0 = System.Diagnostics.Stopwatch.GetTimestamp();
        long _hydBytes = 0, _hydCount = 0, _hydLargest = 0;
        foreach (var t in Tensors)
        {
            ct.ThrowIfCancellationRequested();
            if (!IsPlain(t.Type)) continue;               // quantized: streamed to GPU; never read by the sync dequant path
            long off = GetTensorDataOffset(t);
            if (_regionCache.ContainsKey(off)) continue;  // tied/aliased tensors can share a data offset
            long size = GGMLTypes.TypeSize(t.Type, GetTensorElementCount(t));
            if (size <= 0 || size > int.MaxValue) continue;          // larger than an array: it streams
            int byteSize = (int)size;
            var (buf, _) = await SourceBytesAsync(off, byteSize).ConfigureAwait(false);
            _regionCache[off] = buf;
            _hydBytes += byteSize; _hydCount++;
            if (byteSize > _hydLargest) _hydLargest = byteSize;
        }
        LastHydrateMs = (System.Diagnostics.Stopwatch.GetTimestamp() - _hydT0)
                        * (1000.0 / System.Diagnostics.Stopwatch.Frequency);
        LastHydrateBytes = _hydBytes; LastHydrateTensors = _hydCount; LastHydrateLargestBytes = _hydLargest;
    }

    /// <summary>
    /// Streaming builds (<see cref="InferenceSession.CreateFromGGUFStreamAsync"/>) set this to an empty list BEFORE <c>GGUFGraphBuilder.BuildGraph</c>:
    /// a tensor the builder consumes on the HOST (norms, biases, an F16 / F32 embedding table) is then RECORDED here with the weight names it fills,
    /// instead of being read inside the synchronous build, and <see cref="FillDeferredHostReadsAsync"/> reads exactly those afterwards. Until 2026-11-29
    /// the stream loader hydrated EVERY non-quantized tensor first (<see cref="HydrateNonQuantizedAsync"/>), including the F16 / BF16 linear weights the
    /// builder streams to the device as native low-precision buffers anyway: MEASURED qwen3:1.7b Q8_0 117.9 MB, qwen3:8b Q4_K_M 303.2 MB, smollm2-360m
    /// F16 723.8 MB (the whole file) read into byte[] and kept for the life of the session (audit V1).
    /// </summary>
    internal List<(GGUFTensorInfo Tensor, List<string> Names)>? DeferredHostReads { get; set; }

    /// <summary>Set: the graph makes one vector (or a reranker's scores) of a text in this way, whatever the file is otherwise for. Null: a kind that only makes vectors is built as its file says, every other one to write text.</summary>
    internal (GgufPooling How, bool Normalize)? Pooling { get; set; }

    /// <summary>Record <paramref name="alias"/> as another weight name filled by the deferred read of <paramref name="name"/>; false if that is not deferred.</summary>
    internal bool AddDeferredAlias(string name, string alias)
    {
        if (DeferredHostReads == null) return false;
        foreach (var (_, names) in DeferredHostReads)
            if (names.Contains(name)) { names.Add(alias); return true; }
        return false;
    }

    /// <summary>
    /// Read the tensors <see cref="DeferredHostReads"/> recorded (async: browser streams are async-only), widen each to f32 with the same per-type
    /// decode as <see cref="GetTensorFloat32"/>, and put it under every name it fills. The byte regions are released afterwards.
    /// A page's stored model reads them all in one call where it can (Gemma 4 E2B: 268 tensors of 4 KB), otherwise one after another.
    /// </summary>
    internal async Task FillDeferredHostReadsAsync(Dictionary<string, float[]> weights, CancellationToken ct = default)
    {
        if (DeferredHostReads == null) return;
        var t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        long bytes = 0, largest = 0, count = 0;
        _regionCache ??= new Dictionary<long, byte[]>();
        var added = new List<long>();
        var together = DeferredHostReads.Select(r => (r.Tensor, Piece: 0, Bytes: (int)GGMLTypes.TypeSize(r.Tensor.Type, GetTensorElementCount(r.Tensor)))).Where(p => p.Bytes is > 0 and <= MostReadTogether && !_regionCache.ContainsKey(PlaceOf(p)))
            .DistinctBy(p => PlaceOf(p)).OrderBy(PlaceOf).ToArray();
        LastHydrateTogether = 0;
        if (together.Length > 1 && together.Sum(p => (long)p.Bytes) <= 16 * MostReadTogether)
        {
            using var all = await ReadPiecesAsync(together).ConfigureAwait(false);
            ct.ThrowIfCancellationRequested();
            if (all != null)
            {
                var host = all.ReadBytes(); int at = 0;
                foreach (var p in together)
                {
                    long off = PlaceOf(p); _regionCache[off] = host.AsSpan(at, p.Bytes).ToArray(); added.Add(off); at += p.Bytes;
                    bytes += p.Bytes; count++; largest = Math.Max(largest, p.Bytes);
                }
                LastHydrateTogether = together.Length;
            }
        }
        foreach (var (t, names) in DeferredHostReads.OrderBy(r => GetTensorDataOffset(r.Tensor)))
        {
            ct.ThrowIfCancellationRequested();
            long off = GetTensorDataOffset(t);
            if (!_regionCache.ContainsKey(off))
            {
                int size = (int)GGMLTypes.TypeSize(t.Type, GetTensorElementCount(t));
                var (buf, _) = await SourceBytesAsync(off, size).ConfigureAwait(false);
                _regionCache[off] = buf; added.Add(off);
                bytes += size; count++; largest = Math.Max(largest, size);
            }
            var data = GetTensorFloat32(t) ?? throw new NotSupportedException($"GGUF tensor '{t.Name}' has unsupported type {t.Type}.");
            foreach (var n in names) weights[n] = data;
        }
        foreach (var off in added) _regionCache.Remove(off);
        DeferredHostReads = null;
        LastHydrateMs = (System.Diagnostics.Stopwatch.GetTimestamp() - t0) * (1000.0 / System.Diagnostics.Stopwatch.Frequency);
        LastHydrateBytes = bytes; LastHydrateTensors = count; LastHydrateLargestBytes = largest;
    }

    /// <summary>The largest tensor that <see cref="FillDeferredHostReadsAsync"/> reads together with others: norms and biases, no table of embeddings.</summary>
    private const int MostReadTogether = 1 << 20;
    /// <summary>How many of the last ones came in one call (diagnostic, tests).</summary>
    internal static int LastHydrateTogether { get; private set; }

    /// <summary>Wall ms in the most recent <see cref="HydrateNonQuantizedAsync"/> (diagnostic).</summary>
    public static double LastHydrateMs { get; private set; }
    /// <summary>Bytes it pulled into the managed heap (diagnostic).</summary>
    public static long LastHydrateBytes { get; private set; }
    /// <summary>Non-quantized tensors it read (diagnostic) - the read COUNT, which is what latency scales with.</summary>
    public static long LastHydrateTensors { get; private set; }
    /// <summary>Largest single region read (diagnostic) - separates "small norms" from "a big tensor".</summary>
    public static long LastHydrateLargestBytes { get; private set; }

    /// <summary>Async twin of <see cref="GetTensorRowFloat32"/> — gathers one row over an async stream so the
    /// browser (async-only TorrentReadStream/OPFS) can do the gemma4 host-side token-embedding gather. The
    /// per-type decode is identical to the sync path; only the byte fetch is awaited.</summary>
    public async Task<float[]?> GetTensorRowFloat32Async(GGUFTensorInfo tensor, int rowIndex)
    {
        int rowLen = (int)tensor.Dimensions[0];
        if (rowLen <= 0) return null;
        long rowBytes = GGMLTypes.TypeSize(tensor.Type, rowLen);
        var (buf, b) = await SourceBytesAsync(GetTensorDataOffset(tensor) + (long)rowIndex * rowBytes, (int)rowBytes).ConfigureAwait(false);
        return DecodeRow(tensor, buf, b, rowLen);
    }

    /// <summary>Several rows of a 2D tensor, [rows.Length * ne0], in the order asked for. Each distinct row is read once, in file order,
    /// at its exact size; over files up to <paramref name="inFlight"/> reads run at once (a random row costs a device access, not
    /// bandwidth: 32,768 cold rows on a SATA SSD took 7-8 s one by one, 0.9 s at 32, 0.6 s at 128). Many rows of a file on Windows come through a mapping (<see cref="MappedRows"/>).
    /// A cached browser file reads all rows in one call
    /// (<see cref="Hub.IRangeReadStream"/>); other browser streams have one position: there the reads run one after another.</summary>
    public async Task<float[]> GetTensorRowsFloat32Async(GGUFTensorInfo tensor, int[] rows, CancellationToken ct = default, int inFlight = 128)
    {
        var plan = new RowPlan(this, tensor, rows); await ReadAsync(plan, ct, inFlight).ConfigureAwait(false);
        return plan.Decode();
    }

    /// <summary>The rows as the file has them, each once: row i of <paramref name="rows"/> is number Place[i] of Bytes, which ends with zeros up to a whole word (for a kernel that decodes them on the device).</summary>
    internal async Task<(byte[] Bytes, int[] Place)> GetTensorRowsPackedAsync(GGUFTensorInfo tensor, int[] rows) { var plan = new RowPlan(this, tensor, rows); await ReadAsync(plan, default, 128).ConfigureAwait(false); return plan.Packed(); }
    /// <summary>Synchronous <see cref="GetTensorRowsPackedAsync"/>.</summary>
    internal (byte[] Bytes, int[] Place) GetTensorRowsPacked(GGUFTensorInfo tensor, int[] rows) { var plan = new RowPlan(this, tensor, rows); Read(plan); return plan.Packed(); }

    private async Task ReadAsync(RowPlan plan, CancellationToken ct, int inFlight)
    {
        if (plan.ReadMapped()) { }
        else if (ConcurrentReads && plan.Distinct.Length > 1)
        {
            int next = -1;
            async Task Reader()
            {
                for (int i; (i = Interlocked.Increment(ref next)) < plan.Distinct.Length;)
                    await ReadSourceAsync(plan.Offset(i), plan.Slice(i), ct).ConfigureAwait(false);
            }
            var readers = new Task[Math.Min(Math.Max(1, inFlight), plan.Distinct.Length)];
            for (int r = 0; r < readers.Length; r++) readers[r] = Reader();
            await Task.WhenAll(readers).ConfigureAwait(false);
        }
        else if (plan.Distinct.Length < 2 || !await plan.ReadAtOnceAsync(SourceStream as Hub.IRangeReadStream, ct).ConfigureAwait(false))
            for (int i = 0; i < plan.Distinct.Length; i++) await ReadSourceAsync(plan.Offset(i), plan.Slice(i), ct).ConfigureAwait(false);
    }
    private void Read(RowPlan plan) { if (!plan.ReadMapped()) for (int i = 0; i < plan.Distinct.Length; i++) ReadSource(plan.Offset(i), plan.Slice(i).Span); }

    /// <summary>Pieces of tensors, a tensor's piece i being its bytes from i * Bytes on: one after another in one JS array, read in ONE call (a token's experts, 40 blocks of three tensors: 75 ms with a call a block, 86 with three; Lore, Plans/qwen4-browser-2026-12-23.md). Null when the source is no
    /// <see cref="Hub.IRangeReadStream"/> or it cannot (any more): the overload that reads into host memory then.</summary>
    internal async Task<SpawnDev.SpawnJS.JSObjects.Uint8Array?> ReadPiecesAsync((GGUFTensorInfo Tensor, int Piece, int Bytes)[] pieces)
    {
        if (SourceStream is not Hub.IRangeReadStream file) return null;
        var all = await file.ReadRangesAsync(Array.ConvertAll(pieces, PlaceOf), Array.ConvertAll(pieces, p => p.Bytes)).ConfigureAwait(false);
        long expected = pieces.Sum(p => (long)p.Bytes);
        if (all == null || all.Length == expected) return all;
        long got = all.Length; all.Dispose();
        throw new EndOfStreamException($"{got} bytes for {pieces.Length} pieces of {expected} bytes, the first of '{pieces[0].Tensor.Name}'.");
    }

    /// <summary>The same into host memory, from any source: over files all reads at once, over a stream with one position one after another (nothing else may read it meanwhile).</summary>
    internal async Task ReadPiecesAsync((GGUFTensorInfo Tensor, int Piece, int Bytes)[] pieces, byte[] into)
    {
        var at = new int[pieces.Length]; for (int i = 1; i < at.Length; i++) at[i] = at[i - 1] + pieces[i - 1].Bytes;
        Task Read(int i) => ReadSourceAsync(PlaceOf(pieces[i]), into.AsMemory(at[i], pieces[i].Bytes)).AsTask();
        if (ConcurrentReads) await Task.WhenAll(Enumerable.Range(0, pieces.Length).Select(Read)).ConfigureAwait(false);
        else for (int i = 0; i < pieces.Length; i++) await Read(i).ConfigureAwait(false);
    }

    private long PlaceOf((GGUFTensorInfo Tensor, int Piece, int Bytes) p) => GetTensorDataOffset(p.Tensor) + (long)p.Piece * p.Bytes;

    /// <summary>Synchronous <see cref="GetTensorRowsFloat32Async"/> (one read at a time).</summary>
    public float[] GetTensorRowsFloat32(GGUFTensorInfo tensor, int[] rows)
    {
        var plan = new RowPlan(this, tensor, rows); Read(plan);
        return plan.Decode();
    }

    /// <summary>Whether <see cref="PrefetchTensorRows"/> does anything for this tensor.</summary>
    internal bool CanPrefetchRows(GGUFTensorInfo tensor) { long at = GetTensorDataOffset(tensor); return MappedRows.Serves(FileStreamAt(ref at)); }

    /// <summary>Has the system read the pages of these rows into its file cache, so that <see cref="GetTensorRowsFloat32Async"/> finds them there. May run beside any other read.</summary>
    internal void PrefetchTensorRows(GGUFTensorInfo tensor, int[] rows) => new RowPlan(this, tensor, rows, read: false).PrefetchMapped();

    /// <summary>Reads a whole tensor once, front to back, and drops what it read: afterwards its pages are in the system's file cache. Returns the bytes read; stops early when <paramref name="over"/> says so.
    /// Only for a source made of files (<see cref="CanPrefetchRows"/>). <paramref name="giveWay"/>: true = somebody waits for the same drive, the next piece is read later.</summary>
    internal async Task<long> BringNearAsync(GGUFTensorInfo tensor, CancellationToken over, Func<bool> giveWay)
    {
        long size = GGMLTypes.TypeSize(tensor.Type, tensor.Dimensions[0]) * (tensor.Dimensions.Length > 1 ? tensor.Dimensions[1] : 1), at = GetTensorDataOffset(tensor), done = 0;
        var piece = System.Buffers.ArrayPool<byte>.Shared.Rent(1 << 20);
        try
        {
            while (done < size && !over.IsCancellationRequested)
            {
                if (giveWay()) { await Task.Delay(20, over).ConfigureAwait(false); continue; }
                long offset = at + done; if (FileAt(ref offset) is not { } file) break;
                int n = await RandomAccess.ReadAsync(file, piece.AsMemory(0, (int)Math.Min(piece.Length, size - done)), offset, CancellationToken.None).ConfigureAwait(false);
                if (n == 0) break;
                done += n;
            }
        }
        finally { System.Buffers.ArrayPool<byte>.Shared.Return(piece); }
        return done;
    }

    private sealed class RowPlan
    {
        private readonly GGUFTensorInfo _tensor;
        private readonly int[] _rows;
        private readonly byte[] _bytes;
        private readonly int _rowLen, _rowBytes;
        private readonly long _base;
        private readonly GGUFModel _model;
        public readonly int[] Distinct;   // ascending

        public RowPlan(GGUFModel model, GGUFTensorInfo tensor, int[] rows, bool read = true)
        {
            _model = model; _tensor = tensor; _rows = rows;
            _rowLen = (int)tensor.Dimensions[0];
            _rowBytes = (int)GGMLTypes.TypeSize(tensor.Type, _rowLen);
            _base = model.GetTensorDataOffset(tensor);
            Distinct = (int[])rows.Clone();
            Array.Sort(Distinct);
            int n = 0;
            for (int i = 0; i < Distinct.Length; i++) if (i == 0 || Distinct[i] != Distinct[i - 1]) Distinct[n++] = Distinct[i];
            Array.Resize(ref Distinct, n);
            long have = tensor.Dimensions.Length > 1 ? tensor.Dimensions[1] : 1;
            if (n > 0 && (Distinct[0] < 0 || Distinct[^1] >= have))
                throw new ArgumentOutOfRangeException(nameof(rows), $"rows {Distinct[0]}..{Distinct[^1]} of tensor '{tensor.Name}', which has {have}.");
            _bytes = read ? new byte[((long)n * _rowBytes + 3) / 4 * 4] : Array.Empty<byte>();
        }
        // a tensor lies in one file, whole
        private FileStream? LocalFile(out long first) { first = _base; var file = _model.FileStreamAt(ref first); return MappedRows.Serves(file) ? file : null; }
        /// <summary>All rows through a mapping of the file; false when there are few, the source is not a file, or it cannot be read this way.</summary>
        public bool ReadMapped()
        {
            if (Distinct.Length < MappedRows.Least || LocalFile(out long first) is not { } file) return false;
            return MappedRows.Read(file.SafeFileHandle, first, Distinct, _rowBytes, _bytes);
        }
        public void PrefetchMapped() { if (Distinct.Length > 0 && LocalFile(out long first) is { } file) MappedRows.Prefetch(file.SafeFileHandle, first, Distinct, _rowBytes); }
        public long Offset(int i) => _base + (long)Distinct[i] * _rowBytes;
        /// <summary>All rows in one call of <paramref name="source"/>; false when there is none or it cannot (any more).</summary>
        public async Task<bool> ReadAtOnceAsync(Hub.IRangeReadStream? source, CancellationToken ct)
        {
            if (source == null) return false;
            var offsets = new long[Distinct.Length];
            for (int i = 0; i < offsets.Length; i++) offsets[i] = Offset(i);
            using var all = await source.ReadRangesAsync(offsets, _rowBytes, ct).ConfigureAwait(false);
            if (all == null) return false;
            if (all.Length != (long)Distinct.Length * _rowBytes) throw new EndOfStreamException($"{all.Length} bytes for {Distinct.Length} rows of {_rowBytes}.");
            all.ReadBytes().CopyTo(_bytes, 0);
            return true;
        }
        public Memory<byte> Slice(int i) => _bytes.AsMemory(i * _rowBytes, _rowBytes);
        public (byte[], int[]) Packed() => (_bytes, Array.ConvertAll(_rows, r => Array.BinarySearch(Distinct, r)));
        public float[] Decode()
        {
            var result = new float[(long)_rows.Length * _rowLen];
            MappedRows.InPieces(_rows.Length, (from, to) =>
            {
                for (int i = from; i < to; i++) DecodeRow(_tensor, _bytes, Array.BinarySearch(Distinct, _rows[i]) * _rowBytes, _rowLen).CopyTo(result, (long)i * _rowLen);
            }, Math.Clamp((1 << 17) / _rowLen, 1, 1024));      // 256 rows of 8,960 values (Gemma 4 E2B) are much work too
            return result;
        }
    }

    private static float[] DecodeRow(GGUFTensorInfo tensor, byte[] buf, int b, int rowLen) => Decodes(tensor.Type) ? Decode(tensor.Type, buf, b, rowLen)
        : throw new NotSupportedException($"GGUF row read: no host decoder for {tensor.Type} (tensor '{tensor.Name}').");

    // ── Metadata helpers ──

    public string? GetMetadataString(string key) =>
        Metadata.TryGetValue(key, out var v) && v is string s ? s : null;

    // Real-world GGUF metadata is heterogeneous: a key may hold a scalar, a string, a bool, or an
    // ARRAY (e.g. tokenizer.ggml.tokens is a string[] of 100k+ tokens). Convert.ToInt64/ToSingle THROWS
    // InvalidCastException on an array and FormatException on a non-numeric string. For inspection we
    // want the default, never a crash — a single odd metadata value must not abort inspecting a 9 GB model.
    public long GetMetadataInt(string key, long defaultValue = 0)
    {
        if (!Metadata.TryGetValue(key, out var v) || v is null or Array) return defaultValue;   // a list with a number for each layer: GetMetadataIntArray
        try { return Convert.ToInt64(v); }
        catch (Exception ex) when (ex is InvalidCastException or FormatException or OverflowException)
        { return defaultValue; }
    }

    public float GetMetadataFloat(string key, float defaultValue = 0)
    {
        if (!Metadata.TryGetValue(key, out var v) || v is null or Array) return defaultValue;
        try { return Convert.ToSingle(v); }
        catch (Exception ex) when (ex is InvalidCastException or FormatException or OverflowException)
        { return defaultValue; }
    }

    public string[]? GetMetadataStringArray(string key) =>
        !Metadata.TryGetValue(key, out var v) ? null : v is string[] arr ? arr : (v as GGUFStringList)?.ToArray();

    public float[]? GetMetadataFloatArray(string key)
    {
        if (!Metadata.TryGetValue(key, out var v)) return null;
        if (v is float[] farr) return farr;
        if (v is object[] oarr) return oarr.Select(o => Convert.ToSingle(o)).ToArray();
        return null;
    }

    /// <summary>An array of whole numbers of any type, or null when the file does not have the key or it is no array.</summary>
    public int[]? GetMetadataIntArray(string key)
    {
        if (!Metadata.TryGetValue(key, out var v) || v is not Array a) return null;
        if (v is int[] whole) return (int[])whole.Clone();
        return a.Cast<object>().Select(Convert.ToInt32).ToArray();
    }

    // ── Architecture info ──

    /// <summary>Model architecture (llama, mistral, phi, qwen, gemma, etc.)</summary>
    public string Architecture => GetMetadataString("general.architecture") ?? "unknown";

    /// <summary>Model name.</summary>
    public string Name => GetMetadataString("general.name") ?? "unnamed";

    /// <summary>Context length (max sequence length).</summary>
    public long ContextLength => GetMetadataInt($"{Architecture}.context_length", 2048);

    /// <summary>Hidden dimension (embedding size).</summary>
    public long EmbeddingLength => GetMetadataInt($"{Architecture}.embedding_length", 0);

    /// <summary>Number of transformer layers.</summary>
    public long BlockCount => GetMetadataInt($"{Architecture}.block_count", 0);

    /// <summary>A number of layers as the builders of graphs and caches take it. A graph of thousands of layers takes far more memory than a file that only claims them; the deepest models have about a hundred.</summary>
    internal static int LayersOf(long claimed) => claimed is >= 0 and <= 1024 ? (int)claimed : throw new InvalidDataException($"GGUF: {claimed} layers");

    private Tuple<GGUFTensorInfo[], Dictionary<string, GGUFTensorInfo>>? _byName;

    /// <summary>The tensor of this name, or null. The builders ask thousands of times, so the names are in a table.</summary>
    public GGUFTensorInfo? FindTensor(string name)
    {
        var table = _byName;
        if (table == null || !ReferenceEquals(table.Item1, Tensors))
        {
            var names = new Dictionary<string, GGUFTensorInfo>(Tensors.Length); foreach (var t in Tensors) names.TryAdd(t.Name, t);
            _byName = table = Tuple.Create(Tensors, names);
        }
        return table.Item2.GetValueOrDefault(name);
    }

    /// <summary>Number of attention heads.</summary>
    public long AttentionHeadCount => GetMetadataInt($"{Architecture}.attention.head_count", 0);

    /// <summary>Number of KV heads (for GQA).</summary>
    public long AttentionHeadCountKV => GetMetadataInt($"{Architecture}.attention.head_count_kv", 0);

    /// <summary>Vocabulary size: the tokens the model can answer with. A matrix of a model may have more rows than that (Inkling 2), which only make its number a round one.</summary>
    public long VocabSize
    {
        get
        {
            // tokenizer.ggml.tokens is a STRING ARRAY (the token list); its length IS the vocab size.
            // Must read it via GetMetadataStringArray — the old code called GetMetadataInt on this key,
            // which did Convert.ToInt64(string[]) and threw InvalidCastException on every real LLM GGUF
            // that carries an embedded tokenizer (the 9 GB model exposed it; test.gguf has no tokenizer).
            var tokens = GetMetadataStringArray("tokenizer.ggml.tokens");
            if (tokens is { Length: > 0 }) return tokens.Length;
            return GetMetadataInt($"{Architecture}.vocab_size_unpadded", GetMetadataInt($"{Architecture}.vocab_size", 0));
        }
    }

    /// <summary>Get the absolute data offset for a tensor.</summary>
    public long GetTensorDataOffset(GGUFTensorInfo tensor)
    {
        return DataStartOffset + (long)tensor.DataOffset;
    }

    /// <summary>Get the total element count for a tensor.</summary>
    public long GetTensorElementCount(GGUFTensorInfo tensor)
    {
        long count = 1;
        foreach (var d in tensor.Dimensions) count *= d;
        return count;
    }

    /// <summary>Get raw tensor bytes without dequantizing. For Q4/Q8 weights that will
    /// be dequantized on-the-fly during MatMul via FusedDequantMatMul.</summary>
    public byte[]? GetTensorRawBytes(GGUFTensorInfo tensor)
    {
        long elements = GetTensorElementCount(tensor);
        if (elements <= 0) return null;
        long offset = GetTensorDataOffset(tensor);
        long byteSize = GGMLTypes.TypeSize(tensor.Type, elements);
        if (offset + byteSize > RawData.Length) return null;
        var result = new byte[byteSize];
        Buffer.BlockCopy(RawData, (int)offset, result, 0, (int)byteSize);
        return result;
    }

    /// <summary>True if tensor type is a quantized format that FusedDequantMatMul supports.</summary>
    public static bool IsQuantized(GGMLType type) => type is GGMLType.Q4_0 or GGMLType.Q4_1
        or GGMLType.Q5_0 or GGMLType.Q5_1 or GGMLType.Q8_0 or GGMLType.Q8_1
        or GGMLType.Q2_K or GGMLType.Q3_K or GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q6_K
        or GGMLType.MXFP4 or GGMLType.IQ4_NL || IQBlocks.BlockBytes(type) > 0;

    /// <summary>
    /// Dequantize a SINGLE row (the contiguous ne0 run) of a 2D tensor to float32, reading just that row's
    /// bytes via <see cref="SourceBytes"/> (works on both the in-memory and streaming paths). For
    /// <c>token_embd.weight</c> [n_embd, vocab] this returns token <paramref name="rowIndex"/>'s embedding
    /// without dequantizing the whole multi-GB table. The row length (ne0) is block-aligned for all the
    /// quant types here (256 | 3840 for K-quants, 32 | 3840), so each row decodes independently.
    /// Used by the gemma4 multimodal generation harness to gather text-token embeddings host-side.
    /// </summary>
    public float[]? GetTensorRowFloat32(GGUFTensorInfo tensor, int rowIndex)
    {
        int rowLen = (int)tensor.Dimensions[0];
        if (rowLen <= 0) return null;
        long rowBytes = GGMLTypes.TypeSize(tensor.Type, rowLen);
        var (buf, b) = SourceBytes(GetTensorDataOffset(tensor) + (long)rowIndex * rowBytes, (int)rowBytes);
        return DecodeRow(tensor, buf, b, rowLen);
    }

    private static float[] RowF32(byte[] buf, int b, int n)
    {
        var r = new float[n];
        Buffer.BlockCopy(buf, b, r, 0, n * 4);
        return r;
    }

    private static float[] RowF16(byte[] buf, int b, int n)
    {
        var r = new float[n];
        for (int i = 0; i < n; i++) r[i] = HalfToFloat((ushort)(buf[b + i * 2] | (buf[b + i * 2 + 1] << 8)));
        return r;
    }

    /// <summary>
    /// Read BF16 (GGML type 30) as float32. BF16 is simply the upper 16 bits of an IEEE-754 float32
    /// (1 sign, 8 exponent, 7 mantissa bits), so widening is a pure left-shift into the high half — no
    /// table, no rounding. Used by gemma4's mmproj projection weights (mm.input_projection / mm.a.input_projection).
    /// </summary>
    private static float[] RowBF16(byte[] buf, int b, int n)
    {
        var r = new float[n];
        for (int i = 0; i < n; i++) r[i] = BitConverter.Int32BitsToSingle((buf[b + i * 2] | (buf[b + i * 2 + 1] << 8)) << 16);
        return r;
    }

    /// <summary>MXFP4 window dequant — byte-window port of <see cref="DequantizeMXFP4"/> (17 B/block:
    /// [e:E8M0][16 nibble bytes]; low nibble of byte i = element i, high nibble = element i+16).
    /// value = E2M1[nibble] · 2^(e-127) via the verified library decode (see DequantizeMXFP4).</summary>
    /// <summary>
    /// ggml's IQ4_NL value table (<c>kvalues_iq4nl</c>): a 4-bit index into 16 non-uniform int8 levels.
    /// </summary>
    internal static readonly sbyte[] IQ4NLValues = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

    /// <summary>IQ4_NL rows: 18-byte blocks of 32 ([d:fp16][16 nibble bytes], ggml split order: element i = low nibble of byte i,
    /// i + 16 = high nibble), value = d * <see cref="IQ4NLValues"/>[nibble] (ggml dequantize_row_iq4_nl).</summary>
    private static float[] RowIQ4_NL(byte[] buf, int b, int n)
    {
        var r = new float[n];
        for (int blk = 0; blk < n / 32; blk++)
        {
            int o = b + blk * 18;
            float d = HalfToFloat((ushort)(buf[o] | (buf[o + 1] << 8)));
            for (int i = 0; i < 16; i++)
            {
                r[blk * 32 + i] = d * IQ4NLValues[buf[o + 2 + i] & 0x0F];
                r[blk * 32 + i + 16] = d * IQ4NLValues[buf[o + 2 + i] >> 4];
            }
        }
        return r;
    }

    /// <summary>Get tensor data as float32 (dequantizes if needed).</summary>
    public float[]? GetTensorFloat32(GGUFTensorInfo tensor)
    {
        long elements = GetTensorElementCount(tensor);
        if (elements <= 0) return null;

        long offset = GetTensorDataOffset(tensor);
        // RawData bound only applies to the in-memory path; streaming reads on demand from SourceStream.
        if (SourceStream == null && offset + GGMLTypes.TypeSize(tensor.Type, elements) > RawData.Length) return null;

        if (!Decodes(tensor.Type)) return null;
        var (src, at) = SourceBytes(offset, checked((int)GGMLTypes.TypeSize(tensor.Type, elements)));
        return Decode(tensor.Type, src, at, elements);
    }

    /// <summary>True for the types <see cref="GetTensorFloat32"/> and the row reads decode on the host (every GGUF weight type).</summary>
    public static bool Decodes(GGMLType type) => type is GGMLType.F32 or GGMLType.F16 or GGMLType.BF16 || IsQuantized(type);

    /// <summary>Whole blocks of a type that <see cref="Decodes"/> knows, outside of a GGUF file.</summary>
    internal static float[] DecodeBlocks(GGMLType type, byte[] blocks, long elements) => Decode(type, blocks, 0, elements);

    // One decoder per type, for a whole tensor and for a row (rows are whole blocks), from memory or from bytes read off the source.
    private static float[] Decode(GGMLType type, byte[] src, long offset, long elements) => type switch
    {
        GGMLType.F32 => RowF32(src, (int)offset, (int)elements),
        GGMLType.F16 => RowF16(src, (int)offset, (int)elements),
        GGMLType.BF16 => RowBF16(src, (int)offset, (int)elements),
        GGMLType.IQ4_NL => RowIQ4_NL(src, (int)offset, (int)elements),
        GGMLType.Q8_0 => DequantizeQ8_0(src, offset, elements),
        GGMLType.Q4_0 => DequantizeQ4_0(src, offset, elements),
        GGMLType.Q4_1 => DequantizeQ4_1(src, offset, elements),
        GGMLType.Q5_0 => DequantizeQ5_0(src, offset, elements),
        GGMLType.Q5_1 => DequantizeQ5_1(src, offset, elements),
        GGMLType.Q8_1 => DequantizeQ8_1(src, offset, elements),
        GGMLType.Q2_K => DequantizeQ2_K(src, offset, elements),
        GGMLType.Q3_K => DequantizeQ3_K(src, offset, elements),
        GGMLType.Q4_K => DequantizeQ4_K(src, offset, elements),
        GGMLType.Q5_K => DequantizeQ5_K(src, offset, elements),
        GGMLType.Q6_K => DequantizeQ6_K(src, offset, elements),
        GGMLType.MXFP4 => DequantizeMXFP4(src, offset, elements),
        _ when IQBlocks.BlockBytes(type) > 0 => IQBlocks.Decode(type, src, offset, elements),
        _ => throw new NotSupportedException($"GGUF: no host decoder for {type}."),
    };

    /// <summary>
    /// Dequantize Q8_0: 32 elements per block.
    /// Block layout: [scale:float16] [quants:int8 × 32]
    /// Block size: 2 + 32 = 34 bytes
    /// </summary>
    private static float[] DequantizeQ8_0(byte[] src, long offset, long elements)
    {
        var result = new float[elements];
        int numBlocks = (int)(elements / 32);
        for (int block = 0; block < numBlocks; block++)
        {
            int blockOffset = (int)offset + block * 34;
            ushort scaleHalf = (ushort)(src[blockOffset] | (src[blockOffset + 1] << 8));
            float scale = HalfToFloat(scaleHalf);

            int resultBase = block * 32;
            for (int i = 0; i < 32; i++)
            {
                sbyte q = (sbyte)src[blockOffset + 2 + i];
                result[resultBase + i] = q * scale;
            }
        }
        return result;
    }

    /// <summary>
    /// Dequantize Q4_0: 32 elements per block.
    /// Block layout: [scale:float16] [quants:uint8 × 16] (4-bit packed, 2 per byte)
    /// Block size: 2 + 16 = 18 bytes
    /// Each byte holds two 4-bit values (low nibble first, unsigned, offset by -8)
    /// </summary>
    private static float[] DequantizeQ4_0(byte[] src, long offset, long elements)
    {
        var result = new float[elements];
        int numBlocks = (int)(elements / 32);
        for (int block = 0; block < numBlocks; block++)
        {
            int blockOffset = (int)offset + block * 18;
            ushort scaleHalf = (ushort)(src[blockOffset] | (src[blockOffset + 1] << 8));
            float scale = HalfToFloat(scaleHalf);

            int resultBase = block * 32;
            for (int i = 0; i < 16; i++)
            {
                byte packed = src[blockOffset + 2 + i];
                int lo = (packed & 0x0F) - 8; // unsigned 4-bit, offset by -8
                int hi = (packed >> 4) - 8;
                result[resultBase + i] = lo * scale;
                result[resultBase + i + 16] = hi * scale;
            }
        }
        return result;
    }

    /// <summary>
    /// Dequantize MXFP4 (ggml GGML_TYPE_MXFP4): 32 elements per block, 17 bytes
    /// ([e:E8M0 1 byte][16 packed FP4 nibbles]). Low nibble of byte i is element i, high nibble is
    /// element i+16 (ggml split order). value = E2M1[nibble] · 2^(e-127) — the canonical MX form (OCP
    /// E2M1 element × E8M0 scale, bias 127), identical to ggml's doubled-kvalues × 2^(e-128). The element
    /// decode composes the VERIFIED library primitive <see cref="Float4E2M1Extensions.RawBitsToFloat"/>
    /// (bit-exact ml_dtypes.float4_e2m1fn) — one source of truth shared with the GPU kernels. The
    /// independent CPU oracle the GPU kernels are asserted against is the literal kvalues table in the
    /// unit tests (RefMXFP4), not this production path.
    /// </summary>
    private static float[] DequantizeMXFP4(byte[] src, long offset, long elements)
    {
        var result = new float[elements];
        int numBlocks = (int)(elements / 32);
        for (int block = 0; block < numBlocks; block++)
        {
            int blockOffset = (int)offset + block * 17;
            float d = Float8E8M0Extensions.RawBitsToFloat(src[blockOffset]); // E8M0 scale 2^(e-127) (verified library decode)
            int resultBase = block * 32;
            for (int i = 0; i < 16; i++)
            {
                byte packed = src[blockOffset + 1 + i];
                result[resultBase + i] = Float4E2M1Extensions.RawBitsToFloat(packed & 0x0F) * d;
                result[resultBase + i + 16] = Float4E2M1Extensions.RawBitsToFloat(packed >> 4) * d;
            }
        }
        return result;
    }

    /// <summary>
    /// Dequantize Q4_1: 32 elements per block.
    /// Block layout: [scale:float16] [min:float16] [quants:uint8 × 16]
    /// Block size: 2 + 2 + 16 = 20 bytes
    /// Each byte holds two 4-bit unsigned values (no offset)
    /// value = quant * scale + min
    /// </summary>
    private static float[] DequantizeQ4_1(byte[] src, long offset, long elements)
    {
        var result = new float[elements];
        int numBlocks = (int)(elements / 32);
        for (int block = 0; block < numBlocks; block++)
        {
            int blockOffset = (int)offset + block * 20;
            ushort scaleHalf = (ushort)(src[blockOffset] | (src[blockOffset + 1] << 8));
            ushort minHalf = (ushort)(src[blockOffset + 2] | (src[blockOffset + 3] << 8));
            float scale = HalfToFloat(scaleHalf);
            float min = HalfToFloat(minHalf);

            int resultBase = block * 32;
            for (int i = 0; i < 16; i++)
            {
                byte packed = src[blockOffset + 4 + i];
                int lo = packed & 0x0F;
                int hi = packed >> 4;
                result[resultBase + i] = lo * scale + min;
                result[resultBase + i + 16] = hi * scale + min;
            }
        }
        return result;
    }

    /// <summary>
    /// Dequantize Q5_0: 32 elements per block.
    /// Block layout: [scale:float16] [high_bits:uint8 × 4] [quants:uint8 × 16]
    /// Block size: 2 + 4 + 16 = 22 bytes
    /// 4-bit base + 1 high bit per element
    /// </summary>
    private static float[] DequantizeQ5_0(byte[] src, long offset, long elements)
    {
        var result = new float[elements];
        int numBlocks = (int)(elements / 32);
        for (int block = 0; block < numBlocks; block++)
        {
            int blockOffset = (int)offset + block * 22;
            ushort scaleHalf = (ushort)(src[blockOffset] | (src[blockOffset + 1] << 8));
            float scale = HalfToFloat(scaleHalf);

            // High bits packed in 4 bytes (32 bits for 32 elements)
            uint highBits = (uint)(src[blockOffset + 2] | (src[blockOffset + 3] << 8)
                | (src[blockOffset + 4] << 16) | (src[blockOffset + 5] << 24));

            int resultBase = block * 32;
            for (int i = 0; i < 16; i++)
            {
                byte packed = src[blockOffset + 6 + i];
                int lo = packed & 0x0F;
                int hi = packed >> 4;

                // Add high bit
                lo |= (int)((highBits >> i) & 1) << 4;
                hi |= (int)((highBits >> (i + 16)) & 1) << 4;

                result[resultBase + i] = (lo - 16) * scale;
                result[resultBase + i + 16] = (hi - 16) * scale;
            }
        }
        return result;
    }

    /// <summary>
    /// Dequantize Q5_1: 32 elements per block.
    /// Block layout: [scale:float16] [min:float16] [high_bits:uint8 × 4] [quants:uint8 × 16]
    /// Block size: 2 + 2 + 4 + 16 = 24 bytes
    /// value = quant * scale + min (unsigned 5-bit)
    /// </summary>
    private static float[] DequantizeQ5_1(byte[] src, long offset, long elements)
    {
        var result = new float[elements];
        int numBlocks = (int)(elements / 32);
        for (int block = 0; block < numBlocks; block++)
        {
            int blockOffset = (int)offset + block * 24;
            ushort scaleHalf = (ushort)(src[blockOffset] | (src[blockOffset + 1] << 8));
            ushort minHalf = (ushort)(src[blockOffset + 2] | (src[blockOffset + 3] << 8));
            float scale = HalfToFloat(scaleHalf);
            float min = HalfToFloat(minHalf);

            uint highBits = (uint)(src[blockOffset + 4] | (src[blockOffset + 5] << 8)
                | (src[blockOffset + 6] << 16) | (src[blockOffset + 7] << 24));

            int resultBase = block * 32;
            for (int i = 0; i < 16; i++)
            {
                byte packed = src[blockOffset + 8 + i];
                int lo = packed & 0x0F;
                int hi = packed >> 4;

                lo |= (int)((highBits >> i) & 1) << 4;
                hi |= (int)((highBits >> (i + 16)) & 1) << 4;

                result[resultBase + i] = lo * scale + min;
                result[resultBase + i + 16] = hi * scale + min;
            }
        }
        return result;
    }

    /// <summary>
    /// Dequantize Q8_1: 32 elements per block.
    /// Block layout: [d:float16] [s:float16] [quants:int8 × 32]
    /// Block size: 2 + 2 + 32 = 36 bytes
    /// value = quant * d. The second fp16 is s = d * sum(quants), a dot-product
    /// optimization term in ggml - NOT a minimum; ggml has no dequantize_row_q8_1
    /// and Q8_1 never appears as a GGUF weight type (it is an activation format).
    /// Kept for completeness; previously this wrongly added s as a per-element min.
    /// </summary>
    private static float[] DequantizeQ8_1(byte[] src, long offset, long elements)
    {
        var result = new float[elements];
        int numBlocks = (int)(elements / 32);
        for (int block = 0; block < numBlocks; block++)
        {
            int blockOffset = (int)offset + block * 36;
            ushort scaleHalf = (ushort)(src[blockOffset] | (src[blockOffset + 1] << 8));
            float scale = HalfToFloat(scaleHalf);
            int resultBase = block * 32;
            for (int i = 0; i < 32; i++)
            {
                sbyte q = (sbyte)src[blockOffset + 4 + i];
                result[resultBase + i] = q * scale;
            }
        }
        return result;
    }

    // ═══════════════════════════════════════════════════════════
    //  K-quant dequantization (256 elements per super-block)
    //  Based on llama.cpp quantization format
    // ═══════════════════════════════════════════════════════════

    /// <summary>
    /// Q4_K: 256 elements per super-block, 144 bytes per block.
    /// Layout: [d:fp16(2)] [dmin:fp16(2)] [scales:uint8×12] [quants:uint8×128]
    /// Direct port of ggml dequantize_row_q4_K: the 128 quant bytes are consumed in
    /// FOUR 32-byte chunks; each chunk's LOW nibbles are elements 64t..64t+31 and its
    /// HIGH nibbles are elements 64t+32..64t+63 (two consecutive 6-bit scale/min pairs
    /// per chunk via get_scale_min_k4). NOT a per-16-byte lo/hi split - getting this
    /// order wrong permutes the weights inside every super-block.
    /// </summary>
    private static float[] DequantizeQ4_K(byte[] src, long offset, long elements)
    {
        var result = new float[elements];
        int numBlocks = (int)(elements / 256);
        for (int block = 0; block < numBlocks; block++)
        {
            int bOff = (int)offset + block * 144;
            float d = HalfToFloat((ushort)(src[bOff] | (src[bOff + 1] << 8)));
            float dmin = HalfToFloat((ushort)(src[bOff + 2] | (src[bOff + 3] << 8)));
            int scaleOff = bOff + 4;
            int q = bOff + 16; // 4 + 12 scales = 16
            int y = block * 256;
            int isIdx = 0;

            for (int j = 0; j < 256; j += 64) // four 64-element chunks per super-block
            {
                GetScaleMinK4(src, isIdx + 0, scaleOff, out int sc1, out int m1);
                float d1 = d * sc1; float min1 = dmin * m1;
                GetScaleMinK4(src, isIdx + 1, scaleOff, out int sc2, out int m2);
                float d2 = d * sc2; float min2 = dmin * m2;

                for (int l = 0; l < 32; l++)
                {
                    byte packed = src[q + l];
                    result[y + l] = d1 * (packed & 0x0F) - min1;
                    result[y + 32 + l] = d2 * (packed >> 4) - min2;
                }
                y += 64; q += 32; isIdx += 2;
            }
        }
        return result;
    }

    /// <summary>
    /// ggml get_scale_min_k4: decode the j-th 6-bit (scale, min) pair from the
    /// 12-byte packed scales array of a Q4_K/Q5_K super-block.
    /// </summary>
    private static void GetScaleMinK4(byte[] src, int j, int scaleOff, out int sc, out int m)
    {
        if (j < 4)
        {
            sc = src[scaleOff + j] & 63;
            m = src[scaleOff + j + 4] & 63;
        }
        else
        {
            sc = (src[scaleOff + j + 4] & 0xF) | ((src[scaleOff + j - 4] >> 6) << 4);
            m = (src[scaleOff + j + 4] >> 4) | ((src[scaleOff + j] >> 6) << 4);
        }
    }

    /// <summary>
    /// Q6_K: 256 elements per super-block, 210 bytes per block.
    /// Layout: [ql:uint8×128] [qh:uint8×64] [scales:int8×16] [d:fp16(2)]
    /// Direct port of ggml dequantize_row_q6_K: the super-block is TWO 128-element
    /// halves (ql advances 64, qh 32, scales 8 per half). Within a half, for l in
    /// 0..31: element l = ql[l].lo + qh[l] bits 0-1; element l+32 = ql[l+32].lo +
    /// qh[l] bits 2-3; element l+64 = ql[l].hi + qh[l] bits 4-5; element l+96 =
    /// ql[l+32].hi + qh[l] bits 6-7; all minus 32, scale = sc[l/16 + {0,2,4,6}].
    /// </summary>
    private static float[] DequantizeQ6_K(byte[] src, long offset, long elements)
    {
        var result = new float[elements];
        int numBlocks = (int)(elements / 256);
        for (int block = 0; block < numBlocks; block++)
        {
            int bOff = (int)offset + block * 210;
            float d = HalfToFloat((ushort)(src[bOff + 208] | (src[bOff + 209] << 8)));
            int ql = bOff;
            int qh = bOff + 128;
            int sc = bOff + 192;
            int y = block * 256;

            for (int n = 0; n < 256; n += 128) // two 128-element halves
            {
                for (int l = 0; l < 32; l++)
                {
                    int isIdx = l / 16;
                    int hbits = src[qh + l];
                    int q1 = ((src[ql + l] & 0x0F) | (((hbits >> 0) & 3) << 4)) - 32;
                    int q2 = ((src[ql + l + 32] & 0x0F) | (((hbits >> 2) & 3) << 4)) - 32;
                    int q3 = ((src[ql + l] >> 4) | (((hbits >> 4) & 3) << 4)) - 32;
                    int q4 = ((src[ql + l + 32] >> 4) | (((hbits >> 6) & 3) << 4)) - 32;
                    result[y + l] = d * (sbyte)src[sc + isIdx] * q1;
                    result[y + l + 32] = d * (sbyte)src[sc + isIdx + 2] * q2;
                    result[y + l + 64] = d * (sbyte)src[sc + isIdx + 4] * q3;
                    result[y + l + 96] = d * (sbyte)src[sc + isIdx + 6] * q4;
                }
                y += 128; ql += 64; qh += 32; sc += 8;
            }
        }
        return result;
    }

    /// <summary>
    /// Q2_K: 256 elements, 84 bytes per block.
    /// Layout: [scales:uint8×16] [quants:uint8×64] [d:fp16(2)] [dmin:fp16(2)]
    /// Direct port of ggml dequantize_row_q2_K: two 128-element halves; within a half
    /// the 2-bit quants come from the SAME 32 bytes at increasing shifts (0,2,4,6),
    /// 16-element runs alternating bytes q[0..15] / q[16..31]. Scale byte per run:
    /// low nibble × d, high nibble × dmin.
    /// </summary>
    private static float[] DequantizeQ2_K(byte[] src, long offset, long elements)
    {
        var result = new float[elements];
        int numBlocks = (int)(elements / 256);
        for (int block = 0; block < numBlocks; block++)
        {
            int bOff = (int)offset + block * 84;
            float d = HalfToFloat((ushort)(src[bOff + 80] | (src[bOff + 81] << 8)));
            float dmin = HalfToFloat((ushort)(src[bOff + 82] | (src[bOff + 83] << 8)));
            int q = bOff + 16;
            int y = block * 256;
            int isIdx = 0;

            for (int n = 0; n < 256; n += 128)
            {
                int shift = 0;
                for (int j = 0; j < 4; j++)
                {
                    byte sc = src[bOff + isIdx++];
                    float dl = d * (sc & 0x0F); float ml = dmin * (sc >> 4);
                    for (int l = 0; l < 16; l++)
                        result[y++] = dl * ((src[q + l] >> shift) & 3) - ml;

                    sc = src[bOff + isIdx++];
                    dl = d * (sc & 0x0F); ml = dmin * (sc >> 4);
                    for (int l = 0; l < 16; l++)
                        result[y++] = dl * ((src[q + l + 16] >> shift) & 3) - ml;

                    shift += 2;
                }
                q += 32;
            }
        }
        return result;
    }

    /// <summary>
    /// Q3_K: 256 elements, 110 bytes per block.
    /// Layout: [hmask:uint8×32] [quants:uint8×64] [scales:uint8×12] [d:fp16(2)]
    /// Direct port of ggml dequantize_row_q3_K: quant runs mirror Q2_K (same-32-bytes
    /// at shifts 0/2/4/6 per half); the high bit comes from hmask with a bit-plane mask
    /// m that doubles every run ACROSS the whole super-block (1..128, never resets);
    /// value = 2-bit quant MINUS 4 when the hmask bit is NOT set. The 16 6-bit signed
    /// scales unpack via the ggml kmask aux-word scheme (low 4 bits from bytes 0..7,
    /// high 2 bits from bytes 8..11), then -32.
    /// </summary>
    private static float[] DequantizeQ3_K(byte[] src, long offset, long elements)
    {
        var result = new float[elements];
        int numBlocks = (int)(elements / 256);
        Span<int> scales = stackalloc int[16];
        Span<uint> aux = stackalloc uint[4];
        for (int block = 0; block < numBlocks; block++)
        {
            int bOff = (int)offset + block * 110;
            int hm = bOff;          // high-bit mask: 32 bytes
            int q = bOff + 32;      // quants: 64 bytes (2 bits each)
            int scOff = bOff + 96;  // scales: 12 bytes
            float d = HalfToFloat((ushort)(src[bOff + 108] | (src[bOff + 109] << 8)));

            // ggml kmask scale unpack: aux[0..1] = low nibbles source, aux[2] = high-2-bit source
            uint a0 = (uint)(src[scOff] | (src[scOff + 1] << 8) | (src[scOff + 2] << 16) | (src[scOff + 3] << 24));
            uint a1 = (uint)(src[scOff + 4] | (src[scOff + 5] << 8) | (src[scOff + 6] << 16) | (src[scOff + 7] << 24));
            uint tmp = (uint)(src[scOff + 8] | (src[scOff + 9] << 8) | (src[scOff + 10] << 16) | (src[scOff + 11] << 24));
            const uint kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
            aux[2] = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (a0 & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
            for (int i = 0; i < 16; i++)
                scales[i] = (sbyte)(byte)(aux[i / 4] >> ((i % 4) * 8));

            int y = block * 256;
            int isIdx = 0;
            int mBit = 1;
            for (int n = 0; n < 256; n += 128)
            {
                int shift = 0;
                for (int j = 0; j < 4; j++)
                {
                    float dl = d * (scales[isIdx++] - 32);
                    for (int l = 0; l < 16; l++)
                        result[y++] = dl * (((src[q + l] >> shift) & 3) - ((src[hm + l] & mBit) != 0 ? 0 : 4));

                    dl = d * (scales[isIdx++] - 32);
                    for (int l = 0; l < 16; l++)
                        result[y++] = dl * (((src[q + l + 16] >> shift) & 3) - ((src[hm + l + 16] & mBit) != 0 ? 0 : 4));

                    shift += 2;
                    mBit <<= 1;
                }
                q += 32;
            }
        }
        return result;
    }

    /// <summary>
    /// Q5_K: 256 elements, 176 bytes per block.
    /// Layout: [d:fp16(2)] [dmin:fp16(2)] [scales:uint8×12] [qh:uint8×32] [ql:uint8×128]
    /// Direct port of ggml dequantize_row_q5_K: four 64-element chunks like Q4_K
    /// (lo nibbles of 32 bytes, then hi nibbles, ql advances 32/chunk); the fifth bit
    /// for element l of a chunk comes from qh[l] (qh does NOT advance) under bit-plane
    /// masks u1/u2 that shift left 2 each chunk (lo: 1,4,16,64; hi: 2,8,32,128).
    /// </summary>
    private static float[] DequantizeQ5_K(byte[] src, long offset, long elements)
    {
        var result = new float[elements];
        int numBlocks = (int)(elements / 256);
        for (int block = 0; block < numBlocks; block++)
        {
            int bOff = (int)offset + block * 176;
            float d = HalfToFloat((ushort)(src[bOff] | (src[bOff + 1] << 8)));
            float dmin = HalfToFloat((ushort)(src[bOff + 2] | (src[bOff + 3] << 8)));
            int scOff = bOff + 4;
            int qh = bOff + 16;  // 4 header + 12 scales = 16
            int ql = bOff + 48;  // 16 + 32 high bits = 48
            int y = block * 256;
            int isIdx = 0;
            int u1 = 1, u2 = 2;

            for (int j = 0; j < 256; j += 64)
            {
                GetScaleMinK4(src, isIdx + 0, scOff, out int sc1, out int m1);
                float d1 = d * sc1; float min1 = dmin * m1;
                GetScaleMinK4(src, isIdx + 1, scOff, out int sc2, out int m2);
                float d2 = d * sc2; float min2 = dmin * m2;

                for (int l = 0; l < 32; l++)
                {
                    int hbits = src[qh + l];
                    result[y + l] = d1 * ((src[ql + l] & 0x0F) + ((hbits & u1) != 0 ? 16 : 0)) - min1;
                    result[y + 32 + l] = d2 * ((src[ql + l] >> 4) + ((hbits & u2) != 0 ? 16 : 0)) - min2;
                }
                y += 64; ql += 32; isIdx += 2;
                u1 <<= 2; u2 <<= 2;
            }
        }
        return result;
    }

    // Canonical IEEE-754 half→float widening. The previous hand-rolled version FLUSHED SUBNORMALS TO ZERO
    // (exp==0 → 0f), which silently zeroed any K-quant block whose fp16 scale `d` is subnormal — gemma4's
    // token_embd (Q6_K) has many such small scales, so host-side dequant returned all-zero embedding rows
    // while the GPU path (which decodes subnormals correctly) was fine. BitConverter.UInt16BitsToHalf
    // handles subnormals, ±inf, and NaN correctly, matching the GPU KernelBits.HalfToFloat.
    private static float HalfToFloat(ushort h) => (float)BitConverter.UInt16BitsToHalf(h);
}

/// <summary>
/// Describes a single tensor in a GGUF file.
/// </summary>
public class GGUFTensorInfo
{
    public string Name { get; set; } = "";
    public long[] Dimensions { get; set; } = Array.Empty<long>();
    public GGMLType Type { get; set; }
    public ulong DataOffset { get; set; }

    public int[] Shape => Dimensions.Select(d => (int)d).ToArray();
}

/// <summary>GGML quantization types.</summary>
public enum GGMLType : uint
{
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39, // OCP MXFP4 (block of 32: 1 E8M0 byte + 16 packed FP4 nibbles); used by gpt-oss
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    F8_E4M3 = 43,
    PTQ1_0 = 143,
    /// <summary>NOT a GGUF type (never in a file): Q8_0 regrouped in place on the device by <c>FusedDequantMatMul.RepackQ8_0Grouped</c>. Per 8 blocks
    /// (256 values, the same 272 bytes): the 8 fp16 scales (a 16-byte header), then the 256 int8 values. Rows keep Q8_0's size; K is a multiple of 256.</summary>
    Q8_0G = 1008,
}

/// <summary>GGUF metadata value types.</summary>
public enum GGUFValueType : uint
{
    UInt8 = 0,
    Int8 = 1,
    UInt16 = 2,
    Int16 = 3,
    UInt32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    UInt64 = 10,
    Int64 = 11,
    Float64 = 12,
}

/// <summary>GGML type size calculations.</summary>
public static class GGMLTypes
{
    /// <summary>Values a block of the type holds: a row is a whole number of blocks. 1 for the types with a number for each value.</summary>
    public static int BlockElements(GGMLType type) => IQBlocks.BlockWeights(type) is > 0 and var weights ? weights : type switch
    {
        GGMLType.Q4_0 or GGMLType.Q4_1 or GGMLType.Q5_0 or GGMLType.Q8_0 or GGMLType.Q8_1 or GGMLType.IQ4_NL or GGMLType.MXFP4 => 32,
        GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q6_K or GGMLType.Q8_0G => 256,
        _ => 1,
    };

    /// <summary>Get the total byte size for a tensor of the given type and element count.</summary>
    /// <exception cref="NotSupportedException">A type this version does not know: nobody can say how large its weights are.</exception>
    public static long TypeSize(GGMLType type, long elements) => type switch
    {
        GGMLType.F32 => elements * 4,
        GGMLType.F16 => elements * 2,
        GGMLType.BF16 => elements * 2,
        GGMLType.Q4_0 => elements / 32 * 18,   // 32 elements per block, 18 bytes per block
        GGMLType.IQ4_NL => elements / 32 * 18, // [d:fp16][16 nibble bytes], like Q4_0 with a value table
        GGMLType.Q4_1 => elements / 32 * 20,
        GGMLType.Q5_0 => elements / 32 * 22,
        GGMLType.Q8_0 => elements / 32 * 34,
        GGMLType.Q8_1 => elements / 32 * 36,
        GGMLType.Q4_K => elements / 256 * 144,
        GGMLType.Q5_K => elements / 256 * 176,
        GGMLType.Q6_K => elements / 256 * 210,
        GGMLType.I8 or GGMLType.F8_E4M3 => elements,
        _ when IQBlocks.BlockBytes(type) > 0 => elements / IQBlocks.BlockWeights(type) * IQBlocks.BlockBytes(type),
        GGMLType.MXFP4 => elements / 32 * 17,  // 32 elements per block: 1 E8M0 byte + 16 nibble bytes
        GGMLType.I16 => elements * 2,
        GGMLType.I32 => elements * 4,
        GGMLType.I64 => elements * 8,
        GGMLType.F64 => elements * 8,
        GGMLType.Q8_0G => elements / 256 * 272,
        _ => throw new NotSupportedException($"GGUF: weights of the type {type} are not known here."),
    };

    /// <summary>Bytes of a tensor in its file; 0 for one of a type that is not known here, so that everything else about the file can still be said.</summary>
    internal static long BytesInFile(GGUFModel model, GGUFTensorInfo t) => IQBlocks.BlockBytes(t.Type) > 0 || BlockElements(t.Type) > 1 || GGUFModel.IsPlain(t.Type) ? TypeSize(t.Type, model.GetTensorElementCount(t)) : 0;
}
