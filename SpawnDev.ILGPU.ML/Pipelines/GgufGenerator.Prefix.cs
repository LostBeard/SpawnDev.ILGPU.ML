namespace SpawnDev.ILGPU.ML.Pipelines;

public sealed partial class GgufGenerator
{
    /// <summary>
    /// Writes the beginning of the context that is on the device to <paramref name="to"/>: its tokens and what the model computed for them (K/V). After <see cref="LoadPrefixAsync"/> a prompt that begins with the same tokens reads
    /// only the rest, also in a program that was started again. A long system text costs its time once that way: answer something short with it first (<see cref="GenerationConfig.MaxNewTokens"/> 1), then save.
    /// <para>The size: 2 bytes x tokens x K/V heads x head width x 2 x blocks (4,500 tokens of Llama 3.1 8B: 590 MB). Not while an answer is being written.</para>
    /// <para>A model that keeps states beside its K/V rows (Gated DeltaNet, Mamba, short convolutions: Qwen4, Dory, LFM2 and their like) has them for a few places of the context only: behind the last answer, and in a chat behind the
    /// system text and the last prompt. The file then ends at the last of these places that <paramref name="tokens"/> allows.</para>
    /// </summary>
    /// <param name="tokens">At most this many tokens from the beginning, for example those of the system text; null = all that are there, the last answer too.</param>
    /// <param name="model">What names the model, instead of a fingerprint of the file: for a generator whose stream is closed already. With LoRA adapters it has to be given and has to name them too.</param>
    /// <returns>How many tokens were saved: fewer than asked for when fewer are there, and never those from the first picture on (a picture's number holds for one run only). 0: nothing was written.</returns>
    public async Task<int> SavePrefixAsync(Stream to, int? tokens = null, string? model = null, CancellationToken ct = default)
    {
        string name = await PrefixModelAsync(model, ct).ConfigureAwait(false);
        var ids = _batch != null ? _batch.Decoder.CachedIds : _cachedIds; if (ids == null) return 0;
        int n = Math.Min(ids.Length, tokens ?? int.MaxValue), picture = Array.FindIndex(ids, id => id < 0); if (picture >= 0) n = Math.Min(n, picture);
        if (n <= 0) return 0;
        await _accelerator.SynchronizeAsync().ConfigureAwait(false);
        if (_batch != null) { await PrefixFile.SaveAsync(to, name, _batch.Decoder.PrefixRows, ids[..n], false, Array.Empty<PrefixState>(), ct).ConfigureAwait(false); return n; }
        var (at, mark, drafts) = _session.PrefixToSave(n); if (at <= 0) return 0;
        await PrefixFile.SaveAsync(to, name, _session.PrefixRows(drafts)!, ids[..at], drafts, _session.StatesToSave(at, mark, drafts), ct).ConfigureAwait(false);
        return at;
    }

    /// <summary>
    /// Puts what <see cref="SavePrefixAsync"/> wrote back on the device, in place of the context that is there. The next prompt goes on behind the tokens it has in common with it (<see cref="LastReusedPrefix"/>).
    /// </summary>
    /// <param name="model">As it was given to <see cref="SavePrefixAsync"/>.</param>
    /// <returns>How many tokens are on the device now (at most as many as the context has room for; of a model with states all or none). 0, with nothing changed: the file is of another model, engine or K/V precision, or has the rows of drafts this generator was made without, so save a new one.</returns>
    /// <exception cref="InvalidDataException">The file is damaged or cut off. The context is empty then.</exception>
    public async Task<int> LoadPrefixAsync(Stream from, string? model = null, CancellationToken ct = default)
    {
        string name = await PrefixModelAsync(model, ct).ConfigureAwait(false); if (!EnablePrefixCache) return 0;
        await _accelerator.SynchronizeAsync().ConfigureAwait(false);        // nothing that still runs writes over the rows
        void Keep(int[]? ids) { if (_batch != null) _batch.Decoder.CachedIds = ids; else _cachedIds = ids; }
        var came = await PrefixFile.LoadAsync(from, name, drafts => _batch == null ? _session.PrefixRows(drafts) : drafts ? null : _batch.Decoder.PrefixRows, _maxSeqLen - 1,
            rows => { Keep(null); _session?.ResetGGUFDecode(); return _session?.RoomForAsync(rows, ct) ?? Task.CompletedTask; }, what => _session.StateFromFile(what), ct).ConfigureAwait(false);
        if (came is not var (tokens, drafts)) return 0;
        if (_batch == null) _session.CameFromFile(tokens, drafts);
        await _accelerator.SynchronizeAsync().ConfigureAwait(false);
        Keep(tokens); return tokens.Length;
    }

    private int[]? IdsOnDevice => _batch != null ? _batch.Decoder.CachedIds : _cachedIds;

    /// <summary>The tokens of the context that is on the device: the last prompt and its answer. A picture's places have negative numbers. Empty: nothing is there.</summary>
    public int[] ContextTokenIds => IdsOnDevice?.ToArray() ?? [];

    /// <summary>Whether the model keeps states beside its K/V rows, so that a prompt can go on at some places of the context only (see <see cref="SavePrefixAsync"/>).</summary>
    public bool KeepsStates => _batch == null && _session.HasCursorStates;

    /// <summary>
    /// How many tokens of <paramref name="promptIds"/> would not have to be read, if it were the next prompt. Changes nothing. With pictures in the context it is at most this many: their places count as equal here.
    /// </summary>
    public int GoesOnFrom(ReadOnlySpan<int> promptIds)
    {
        if (!EnablePrefixCache || IdsOnDevice is not { } there) return 0;
        int p = 0, most = Math.Min(there.Length, promptIds.Length - 1); while (p < most && (there[p] == promptIds[p] || there[p] < 0)) p++;
        if (_batch != null) return p;
        return p < MinReusePrefix ? 0 : _session.WouldGoOnFrom(p);
    }

    /// <summary>How many tokens <see cref="SavePrefixAsync"/> would save with the same <paramref name="tokens"/>, and about how many bytes that are, with the states of a model that has some. Changes nothing.</summary>
    public (int Tokens, long Bytes) PrefixToSave(int? tokens = null)
    {
        if (IdsOnDevice is not { } ids) return (0, 0);
        int n = Math.Min(ids.Length, tokens ?? int.MaxValue), picture = Array.FindIndex(ids, id => id < 0); if (picture >= 0) n = Math.Min(n, picture);
        if (n <= 0) return (0, 0);
        bool drafts = false; int mark = -1; if (_batch == null) (n, mark, drafts) = _session.PrefixToSave(n);
        var rows = _batch != null ? _batch.Decoder.PrefixRows : _session.PrefixRows(drafts);
        return n <= 0 || rows == null ? (0, 0) : (n, n * (4 + rows.RowBytes.Sum(b => (long)b)) + (_batch != null ? 0 : _session.StatesToSave(n, mark, drafts).Sum(s => s.View.Length * 4)));
    }

    private string? _prefixModel;

    private async Task<string> PrefixModelAsync(string? given, CancellationToken ct)
    {
        if (given == null && (_hasLora || Lora != null)) throw new NotSupportedException("with LoRA adapters the prefix belongs to the model and the adapters: give a name for both (model)");
        // the engines give the rows other kernels made, and the batch decoder may turn the heads another way: neither takes the other's
        return $"{Engine}|{given ?? (_prefixModel ??= await PrefixFile.ModelAsync(Gguf, ct).ConfigureAwait(false))}";
    }
    private bool _hasLora;      // in the session's graph
}
