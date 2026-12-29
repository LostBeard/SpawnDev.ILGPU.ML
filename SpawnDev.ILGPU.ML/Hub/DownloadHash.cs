using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.SpawnJS.Toolbox;

namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>
/// The sha256 of a file while it is downloaded in a browser, for <see cref="HttpModelDownloader"/>: each part is hashed in a worker (<see cref="Sha256Worker"/>) after it was written, beside the next write. It never fails a
/// download: when it cannot go on, <see cref="FinishAsync"/> says why there is no hash, which is "not checked" and never "damaged".
/// </summary>
internal sealed class DownloadHash : IDisposable
{
    /// <summary>So much of what is stored already is read and hashed before a download goes on; more is left unchecked.</summary>
    internal const long MostToCatchUp = 256L << 20;

    private Sha256Worker? _sha;
    private string? _whyNot;
    private Task _running = Task.CompletedTask;
    private byte[]? _state;

    private DownloadHash() { }

    /// <summary>Starts the worker; for a download that goes on at <paramref name="from"/>, with the state that is kept for it and the bytes since then.</summary>
    internal static async Task<DownloadHash> BeginAsync(IModelStore store, string key, long from, CancellationToken ct)
    {
        var hash = new DownloadHash();
        try
        {
            byte[]? state = null; long have = 0;
            if (from > 0)
            {
                foreach (var kept in store is IHashStateStore states ? await states.GetHashStatesAsync(key, ct).ConfigureAwait(false) : [])
                {
                    long length; try { length = Sha256Worker.LengthOf(kept); } catch (ArgumentException) { continue; }
                    if (length <= from && (state == null || length > have)) { state = kept; have = length; }
                }
                if (from - have > MostToCatchUp) { hash._whyNot = $"{from - have:N0} bytes were stored before without being hashed"; return hash; }
            }
            hash._sha = await Sha256Worker.Create(state).ConfigureAwait(false);
            if (have < from) await hash.CatchUpAsync(store, key, have, from, ct).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is not OperationCanceledException) { hash.GiveUp(ex.Message); }
        catch { hash.Dispose(); throw; }
        return hash;
    }

    private async Task CatchUpAsync(IModelStore store, string key, long at, long to, CancellationToken ct)
    {
        if (store is not IHashStateStore stored) throw new NotSupportedException("this store cannot read what it has of a download");
        while (at < to)
        {
            using var part = await stored.ReadStoredAsync(key, at, (int)Math.Min(16 << 20, to - at), ct).ConfigureAwait(false);
            if (part.Length == 0) throw new IOException($"what is stored ends at {at:N0} of {to:N0} bytes");
            at += part.Length;
            await _sha!.Append(part, true).ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Gives a part that has been written to the hash, and does not wait for it, but for the one before: so one part waits at most. <paramref name="own"/>: the array is not needed any more and is handed over.
    /// </summary>
    internal async Task AppendAsync(Uint8Array part, bool own)
    {
        await _running.ConfigureAwait(false);
        if (_sha is not { } sha) return;
        _running = RunAsync(sha.Append(part, own), sha);

        async Task RunAsync(Task append, Sha256Worker on)
        {
            try { await append.ConfigureAwait(false); _state = await on.ExportState().ConfigureAwait(false); }
            catch (Exception ex) { GiveUp(ex.Message); }
        }
    }

    /// <summary>The newest state that nobody has taken yet, to be kept for a download that goes on later.</summary>
    internal byte[]? TakeState() { var state = _state; _state = null; return state; }

    /// <summary>The hash of all <paramref name="stored"/> bytes, or why there is none.</summary>
    internal async Task<(string? Sha256, string? WhyNot)> FinishAsync(long stored)
    {
        await _running.ConfigureAwait(false);
        if (_sha is not { } sha) return (null, _whyNot);
        if (sha.Length != stored) return (null, $"{sha.Length:N0} of {stored:N0} bytes were hashed");
        try { return (await sha.Finish().ConfigureAwait(false), null); }
        catch (Exception ex) { GiveUp(ex.Message); return (null, _whyNot); }
    }

    private void GiveUp(string why) { _whyNot ??= why; _sha?.Dispose(); _sha = null; _state = null; }

    public void Dispose() { _whyNot ??= "the download has ended"; _sha?.Dispose(); _sha = null; }
}
