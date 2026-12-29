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
        Volatile.Write(ref _reached, pastLen);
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
