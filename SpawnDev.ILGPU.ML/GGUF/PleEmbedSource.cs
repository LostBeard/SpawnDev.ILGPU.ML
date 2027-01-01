using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.GGUF;

/// <summary>
/// Host side of Qwen4's PLE (per-layer n-gram hash embedding, GGUF arch qwen4exp): turns token ids into the
/// rows of <c>per_layer_token_embd</c> and reads those rows from the model. llama.cpp does the same on the host
/// (qwen4exp.cpp llm_graph_input_qwen4exp_ple: "ggml has no int64 and no xor"); WebGPU has no 64-bit integers
/// either. The table of Qwen4-35B-A3B is 160M rows x 128 (11.5 GB of IQ4_NL): a token needs 16 rows, so the rows
/// are read on demand through <see cref="GGUFModel.GetTensorRowsFloat32Async"/> and the table is never resident.
/// <code>
///   ctx = [t_i, t_{i-1}, .. t_{i-ngram+1}]     a missing predecessor, or anything at or before an EOS in the
///                                              window, reads as EOS; the token's own EOS does not cut
///   for n in 2..ngram:  mixed = (ctx[0]*m[0]) ^ .. ^ (ctx[n-1]*m[n-1])         (uint64 wraparound)
///       for g in 0..per-1:  h = (n-2)*per + g;  row[h] = mixed % vocab[h] + offset[h]
///   embd[i] = concat over h of table[row[h]]                                    n_heads * head_dim values
/// </code>
/// The token history is POSITION-addressed (the token at absolute position p), so running a decode cursor again
/// is idempotent and a KV-prefix reuse that jumps the cursor back keeps a valid history: the three per-step
/// state contracts in CLAUDE.md hold without a snapshot.
/// </summary>
public sealed class PleEmbedSource
{
    private readonly GGUFModel _model;
    private readonly GGUFTensorInfo _table;
    private readonly int _ngram, _per;
    private readonly long _eos;
    private readonly ulong[] _mult, _offs, _voc;
    private readonly bool _paired;
    private int[] _history = new int[256];

    /// <summary>Number of hash heads (rows a token gathers).</summary>
    public int Heads { get; }
    /// <summary>Values per row.</summary>
    public int HeadDim { get; }
    /// <summary>Width of one token's embedding: Heads * HeadDim (= n_embd for Qwen4).</summary>
    public int Dim => Heads * HeadDim;

    private PleEmbedSource(GGUFModel model, GGUFTensorInfo table)
    {
        _model = model; _table = table;
        string a = model.Architecture;
        _ngram = (int)model.GetMetadataInt($"{a}.ple.ngram_size");
        _per = (int)model.GetMetadataInt($"{a}.ple.heads_per_ngram");
        _eos = model.GetMetadataInt($"{a}.ple.eos_token_id");
        HeadDim = (int)model.GetMetadataInt($"{a}.embedding_length_per_layer_input");
        Heads = (_ngram - 1) * _per;
        _mult = U64(model, $"{a}.ple.layer_multipliers", _ngram);
        _offs = U64(model, $"{a}.ple.head_offsets", Heads);
        _voc = U64(model, $"{a}.ple.head_vocab_sizes", Heads);
        if (_ngram < 2 || Heads <= 0 || HeadDim <= 0) throw new InvalidDataException($"PLE: bad hash metadata (ngram {_ngram}, heads {Heads}, dim {HeadDim}).");
        // 256-block quant types store the table row-paired: stored row r holds rows 2r and 2r+1.
        _paired = (int)table.Dimensions[0] == 2 * HeadDim;
        if (!_paired && (int)table.Dimensions[0] != HeadDim)
            throw new InvalidDataException($"PLE: table row length {table.Dimensions[0]} is neither {HeadDim} nor {2 * HeadDim}.");
        long need = 0;
        for (int h = 0; h < Heads; h++)
        {
            if (_voc[h] == 0) throw new InvalidDataException($"PLE: head {h} has an empty row range.");
            need = Math.Max(need, (long)(_offs[h] + _voc[h]));
        }
        long have = (long)table.Dimensions[1] * (_paired ? 2 : 1);
        if (need > have || need > int.MaxValue)
            throw new InvalidDataException($"PLE: the head ranges need {need} rows, the table has {have}.");
    }

    // gemma4 E-models (E2B/E4B): no hash; a token's row IS its id, and the row holds every layer's slice
    // (n_layer * n_embd_per_layer values). llama.cpp gemma4.cpp build_inp_per_layer: get_rows(per_layer_tok_embd, tokens).
    private readonly bool _direct;

    private PleEmbedSource(GGUFModel model, GGUFTensorInfo table, bool direct)
    {
        _model = model; _table = table; _direct = direct;
        _mult = _offs = _voc = Array.Empty<ulong>();
        Heads = 1;
        HeadDim = (int)table.Dimensions[0];
    }

    /// <summary>The source for a model with a PLE table, or null when the model has none.</summary>
    public static PleEmbedSource? TryCreate(GGUFModel model)
    {
        GGUFTensorInfo? table = null;
        foreach (var t in model.Tensors) if (t.Name == "per_layer_token_embd.weight") { table = t; break; }
        if (table == null) return null;
        // gemma4 per-layer embeddings: a plain per-token lookup (no n-gram hash metadata).
        if ((model.Architecture.StartsWith("gemma4", StringComparison.Ordinal) || model.Architecture == "gemma3n")
            && model.GetMetadataInt($"{model.Architecture}.embedding_length_per_layer_input") > 0)
            return new PleEmbedSource(model, table, direct: true);
        if (model.GetMetadataInt($"{model.Architecture}.ple.ngram_size") <= 0) return null;
        return new PleEmbedSource(model, table);
    }

    private static ulong[] U64(GGUFModel model, string key, int min)
    {
        if (!model.Metadata.TryGetValue(key, out var v) || v is not Array arr || arr.Length < min)
            throw new InvalidDataException($"PLE: metadata '{key}' is missing or has fewer than {min} entries.");
        var r = new ulong[arr.Length];
        for (int i = 0; i < r.Length; i++) r[i] = Convert.ToUInt64(arr.GetValue(i));
        return r;
    }

    /// <summary>The tokens from position 0 on, of a context that came from a file: the rows of the next tokens depend on them.</summary>
    internal void Remember(ReadOnlySpan<int> tokens)
    {
        if (tokens.Length > _history.Length) Array.Resize(ref _history, Math.Max(tokens.Length, _history.Length * 2));
        tokens.CopyTo(_history);
    }

    /// <summary>Table rows for <paramref name="tokens"/> at absolute positions pastLen.., [tokens * Heads], token-major.
    /// Records the tokens in the position-addressed history; positions before pastLen come from it.</summary>
    public int[] Rows(ReadOnlySpan<int> tokens, int pastLen)
    {
        Volatile.Write(ref _reached, pastLen); Volatile.Write(ref _asked, Environment.TickCount64);
        if (_direct) return tokens.ToArray();
        int end = pastLen + tokens.Length;
        if (end > _history.Length) Array.Resize(ref _history, Math.Max(end, _history.Length * 2));
        tokens.CopyTo(_history.AsSpan(pastLen));
        var rows = new int[tokens.Length * Heads];
        Span<long> ctx = stackalloc long[_ngram];
        for (int i = 0; i < tokens.Length; i++)
        {
            int pos = pastLen + i;
            ctx[0] = _history[pos];
            bool cut = false;
            for (int s = 1; s < _ngram; s++)
            {
                long t = cut || pos - s < 0 ? -1 : _history[pos - s];
                cut = cut || t < 0 || t == _eos;
                ctx[s] = cut ? _eos : t;
            }
            for (int n = 2; n <= _ngram; n++)
            {
                ulong mixed = unchecked((ulong)ctx[0] * _mult[0]);
                for (int j = 1; j < n; j++) mixed ^= unchecked((ulong)ctx[j] * _mult[j]);
                for (int g = 0; g < _per; g++)
                {
                    int h = (n - 2) * _per + g;
                    rows[i * Heads + h] = (int)(mixed % _voc[h] + _offs[h]);
                }
            }
        }
        return rows;
    }

    /// <summary>The PLE embeddings [tokens, Dim] for tokens at absolute positions pastLen.. (sync row reads).</summary>
    public float[] Embed(ReadOnlySpan<int> tokens, int pastLen)
    {
        var rows = Rows(tokens, pastLen);
        return Place(rows, _model.GetTensorRowsFloat32(_table, Stored(rows)));
    }

    /// <summary>Whether a kernel can decode the table's rows (<see cref="Kernels.FusedDequantGather"/>): then they go to the device as the file has them. Env GGUF_PLE_PACKED=0 is the A/B.
    /// MEASURED before it (RTX 4070, Gemma 4 E2B, 256 tokens of 8,960 values): 30 of the prompt's 80 ms.</summary>
    internal bool Packed => PackedRows && !_paired && Kernels.FusedDequantGather.Reads(_table.Type, HeadDim);
    internal static bool PackedRows = Environment.GetEnvironmentVariable("GGUF_PLE_PACKED") != "0";
    internal GGMLType Type => _table.Type;
    /// <summary>
    /// Whether the whole table goes to the device beside the model (Gemma 4 E2B and E4B: 1.9 GB beside 1.4 and 3.3 GB of weights). A step then takes its row there, by the token the step before it wrote, and can be queued before the host has
    /// read that token; with the rows from the host it waits for it. null = where steps are recorded (CUDA, WebGPU) and the device says that there is room (<see cref="BringToDeviceAsync"/>). Env GGUF_PLE_ON_DEVICE=1 (always) / 0 (never).
    /// </summary>
    public static bool? OnDevice = Environment.GetEnvironmentVariable("GGUF_PLE_ON_DEVICE") switch { "1" => true, "0" => false, _ => null };
    /// <summary>The table on the device, or null: its rows come from the host.</summary>
    internal PleDeviceTable? Table => _onDevice is { Gone: false } there ? there : null;
    private PleDeviceTable? _onDevice; private long _margin; private bool _refused;
    /// <summary>Rows of the table.</summary>
    internal int TableRows => (int)_table.Dimensions[1];
    /// <summary>
    /// Brings the table to the device when it is not there and there is room for it and <paramref name="besides"/>, what the model still takes for a run. Nothing comes for a table that is no plain lookup, has no kernel or is too large for one
    /// buffer, and nothing where the device does not say what is free. A table that was asked for while an answer ran comes back only when there is more room than the last time.
    /// </summary>
    internal async Task BringToDeviceAsync(Accelerator accelerator, long besides, CancellationToken ct = default)
    {
        if (Table != null || _refused || OnDevice == false) return;
        long size = GGMLTypes.TypeSize(_table.Type, _table.Dimensions[0]) * _table.Dimensions[1];      // the kernels count bytes in 32 bits
        if (!_direct || !Packed || accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.WebGPU or AcceleratorType.OpenCL) || size > Math.Min(int.MaxValue - 3, accelerator.MaxBufferLengthInBytes)) { _refused = true; return; }
        if (_onDevice is { AskedFor: true }) { _margin += 512L << 20; _onDevice = null; }
        if (OnDevice == null)
        {
            if (accelerator.AcceleratorType == AcceleratorType.OpenCL || !accelerator.TryGetFreeMemory(out long free)) return;
            if (free + accelerator.ReclaimableDeviceBytes() < size + besides + _margin) return;
        }
        // Somebody who needs its memory while it comes gets it, too: it is held as by an answer, and the reads stop.
        PleDeviceTable? table = null; bool behind = ComesBehind; var clock = System.Diagnostics.Stopwatch.StartNew();
        try
        {
            var buffer = accelerator.Allocate1D<byte>((size + 3) & ~3L); table = new(accelerator, buffer); table.Enter();
            if (behind) { if (!await FromRangesAsync(accelerator, (IBrowserMemoryBuffer)buffer.Buffer, size, table, ct).ConfigureAwait(false)) { _noRanges = true; table.Dispose(); return; } }      // the stream has one position, which the prompt may be using: with the next answer
            else await using (var bytes = _model.OpenTensorStream(_table.Name)) await Hub.UploadRoom.CopyAsync(accelerator, buffer.View.SubView(0, size), bytes, size, ct).ConfigureAwait(false);
        }
        catch (Exception e) { table?.Dispose(); if (e is OperationCanceledException) throw; if (!_refused) Console.WriteLine($"[PleEmbedSource] the table stays on the host: {e.Message}"); _refused = true; return; }
        if (_refused) { table.Dispose(); return; }      // released meanwhile
        _onDevice = table; table.Leave();
        if (behind) Console.WriteLine($"[PleEmbedSource] the per-layer table came behind the load: {size >> 20:N0} MB in {clock.Elapsed.TotalSeconds:F1} s{(table.Gone ? ", and its memory was asked for" : "")}");
    }
    /// <summary>
    /// Whether the table can come while a prompt already runs: a file of the browser's cache, read in ranges, which know no position. The prompt takes its rows from the file, and so do the tokens that are written before the table is there.
    /// MEASURED before it (Gemma 4 E2B in Chrome): 8.2 s of waiting for the first token with the file on a USB disk, 1.7 from the system's file cache.
    /// </summary>
    internal bool ComesBehind => OperatingSystem.IsBrowser() && !_noRanges && _model.SourceStream is Hub.IRangeReadStream;
    private bool _noRanges;
    /// <summary>Tests: the table that comes behind a load waits for this.</summary>
    internal static Task? HeldBack;
    // Two reads of 16 MB at a time, each in four ranges, which the reader's workers share. False: this file cannot be read in ranges (any more).
    private async Task<bool> FromRangesAsync(Accelerator accelerator, IBrowserMemoryBuffer to, long size, PleDeviceTable table, CancellationToken ct)
    {
        const int Range = 4 << 20, Ranges = 4; var file = (Hub.IRangeReadStream)_model.SourceStream!; long start = _model.GetTensorDataOffset(_table), next = 0; bool none = false;
        async Task ReadAsync()
        {
            if (HeldBack is { } held) await held.ConfigureAwait(false);
            while (next < size && !none && !_refused && !table.AskedFor)
            {
                ct.ThrowIfCancellationRequested();
                long at = next; int bytes = (int)Math.Min((long)Range * Ranges, size - at); next += bytes; int n = (bytes + Range - 1) / Range; var (offsets, counts) = (new long[n], new int[n]);
                for (int i = 0; i < n; i++) (offsets[i], counts[i]) = (start + at + (long)i * Range, Math.Min(Range, bytes - i * Range));
                using var part = await file.ReadRangesAsync(offsets, counts, ct).ConfigureAwait(false);
                if (part == null) { none = true; return; }
                if (part.Length != bytes) throw new EndOfStreamException($"{part.Length} of {bytes} bytes of the per-layer table at {at}.");
                if (!_refused) { to.CopyFromJS(part, at); await Hub.UploadRoom.WroteAsync(accelerator, bytes).ConfigureAwait(false); }
            }
        }
        await Task.WhenAll(ReadAsync(), ReadAsync()).ConfigureAwait(false); return !none;
    }
    internal void ReleaseTable() { _onDevice?.Dispose(); _onDevice = null; _refused = true; }

    /// <summary>What <see cref="Embed"/> decodes: the rows of the file, each once, and which of them each head of each token takes.</summary>
    internal (byte[] Bytes, int[] Place) PackedOf(ReadOnlySpan<int> tokens, int pastLen) => _model.GetTensorRowsPacked(_table, Rows(tokens, pastLen));
    /// <summary>Async twin of <see cref="PackedOf"/>.</summary>
    internal Task<(byte[] Bytes, int[] Place)> PackedOfAsync(int[] tokens, int pastLen) => _model.GetTensorRowsPackedAsync(_table, Rows(tokens, pastLen));

    /// <summary>Async twin of <see cref="Embed"/> for sources that only read asynchronously (browser streams).</summary>
    public async Task<float[]> EmbedAsync(int[] tokens, int pastLen)
    {
        var rows = Rows(tokens, pastLen);
        return Place(rows, await _model.GetTensorRowsFloat32Async(_table, Stored(rows)).ConfigureAwait(false));
    }

    /// <summary>
    /// A prompt that runs in parts of <paramref name="part"/> tokens is about to start: has the system read the rows of all its parts into the file cache while the first ones run, so only the first waits for
    /// the disk. At most 8 parts ahead of the one that runs. Dispose = the prompt is over: no part is
    /// started any more, and the one that is being read is waited for, so nothing holds the file afterwards. Null when the model's file cannot be read this way.
    /// </summary>
    public IAsyncDisposable? ReadAhead(int[] tokens, int pastLen, int part)
    {
        if (!CanReadAhead) return null;
        var rows = Stored(Rows(tokens, pastLen));
        var stop = new CancellationTokenSource(); var over = stop.Token;
        _reached = pastLen;
        var reads = Task.Run(async () =>
        {
            try
            {
                for (int at = 0; at < tokens.Length && !over.IsCancellationRequested; at += part)
                {
                    while (pastLen + at > Volatile.Read(ref _reached) + 8L * part) await Task.Delay(10, over).ConfigureAwait(false);
                    _model.PrefetchTensorRows(_table, rows[(at * Heads)..(Math.Min(at + part, tokens.Length) * Heads)]);
                }
            }
            catch { }   // only a head start: the part that needs the rows reads them itself, and reports what goes wrong
        });
        return new Over(stop, reads);
    }

    /// <summary>
    /// Reads the table once behind the load of the model, so that a prompt finds its rows in the system's file cache. MEASURED 2026-12-29 (RTX 4070, Gemma 4 E4B, rows of 7 KB out of 1.9 GB): 93 us a row from the disk, 26 from the cache.
    /// Only when the table fits into free memory with <see cref="KeepFree"/> to spare: the pages stay the system's, which gives them to any program that needs memory. Dispose = stop, and wait for the read that runs, so nothing holds
    /// the file afterwards. Null: nothing to do. Env GGUF_PLE_NEAR=0 is the A/B.
    /// </summary>
    internal TableRead? BringNear()
    {
        long size = GGMLTypes.TypeSize(_table.Type, _table.Dimensions[0]) * _table.Dimensions[1];
        if (!Near || !CanReadAhead || Kernels.HostRoom.Free().Free < size + KeepFree) return null;
        return new TableRead(_model, _table, RowsAreWanted);
    }
    /// <summary>
    /// Whether tokens asked for rows within the last <see cref="QuietMs"/>: the table read behind the load waits then. A token needs one small read, and behind a piece of 1 MB it waited for that, too: with the model on a network drive (8 ms a piece)
    /// Gemma 4 E2B wrote 90 tokens a second instead of 199 until the table was through (seen by Data and Tuvok, 2026-12-30).
    /// </summary>
    internal bool RowsAreWanted() => Environment.TickCount64 - Volatile.Read(ref _asked) < QuietMs;
    internal static int QuietMs = 100;
    private long _asked = long.MinValue / 2;
    internal static bool Near = Environment.GetEnvironmentVariable("GGUF_PLE_NEAR") != "0";
    /// <summary>What stays free beside the table.</summary>
    internal const long KeepFree = 2L << 30;

    internal sealed class TableRead : IDisposable
    {
        private readonly CancellationTokenSource _stop = new();
        /// <summary>The bytes read when it is over.</summary>
        public Task<long> Done { get; }
        public TableRead(GGUFModel model, GGUFTensorInfo table, Func<bool>? giveWay = null)
        {
            var over = _stop.Token;
            Done = Task.Run(async () => { try { return await model.BringNearAsync(table, over, giveWay ?? (() => false)).ConfigureAwait(false); } catch { return 0L; } });      // only a head start: whoever needs a row reads it, and reports what goes wrong
        }
        public void Dispose() { _stop.Cancel(); Done.Wait(); }      // one piece of 1 MB at most
    }

    /// <summary>Whether <see cref="ReadAhead"/> does anything with this model's file.</summary>
    public bool CanReadAhead => _model.CanPrefetchRows(_table);

    private int _reached;   // the position of the last tokens asked for
    private sealed class Over(CancellationTokenSource stop, Task reads) : IAsyncDisposable { public async ValueTask DisposeAsync() { stop.Cancel(); await reads.ConfigureAwait(false); } }

    private int[] Stored(int[] rows) => _paired ? Array.ConvertAll(rows, r => r >> 1) : rows;

    // the head's half of each stored row (a paired table), or the rows as they are
    private float[] Place(int[] rows, float[] stored)
    {
        if (!_paired) return stored;
        var e = new float[rows.Length * HeadDim];
        for (int k = 0; k < rows.Length; k++) Array.Copy(stored, (2 * k + (rows[k] & 1)) * HeadDim, e, k * HeadDim, HeadDim);
        return e;
    }
}
