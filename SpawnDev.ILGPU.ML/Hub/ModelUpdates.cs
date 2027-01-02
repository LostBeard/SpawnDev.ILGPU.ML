using System.Security.Cryptography;
using SpawnDev.SpawnJS.Toolbox;

namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>What a host publishes for a file: its sha256 and, where the list says it, its size and when it was last changed.</summary>
internal readonly record struct ModelFileHash(string Sha256, long? Bytes, DateTimeOffset? Changed);

/// <summary>The answer to "is there a newer version of this stored file?".</summary>
public enum ModelFileState
{
    /// <summary>It cannot be said; <see cref="ModelFileUpdate.Why"/> says why. No reason to offer an update, and none to say that the file is current.</summary>
    Unknown,
    /// <summary>The stored bytes are the ones that a download would bring now.</summary>
    Same,
    /// <summary>A download would bring other bytes now: the file was replaced under its name.</summary>
    Newer,
}

/// <summary>One file of a model, compared with what is published for it now (<see cref="IModelSource.CheckForUpdatesAsync"/>).</summary>
/// <param name="File">The file's path in its repository.</param>
/// <param name="State">Same, newer or unknown.</param>
/// <param name="StoredSha256">The sha256 recorded with the stored copy, or null.</param>
/// <param name="PublishedSha256">The sha256 of what a download would bring now, or null when nobody said it: Hugging Face has none for small files, which are compared by git's hash.</param>
/// <param name="PublishedBytes">Its size, for the question whether there is room for it beside the stored copy; null when the list does not say it.</param>
/// <param name="PublishedAt">When it was last changed there (Hugging Face's last commit of the file); null when nobody says it.</param>
/// <param name="Why">With <see cref="ModelFileState.Unknown"/>: the reason, for people.</param>
public sealed record ModelFileUpdate(string File, ModelFileState State, string? StoredSha256, string? PublishedSha256, long? PublishedBytes, DateTimeOffset? PublishedAt, string? Why);

/// <summary>
/// Whether stored model files were replaced where they came from. A publisher can put new bytes under an old name, even with the old size (Unsloth did so with its Qwen4 files in 2026-12), and an application that has the file stored never
/// notices. The hosts' lists are asked anew at every call: one or two small requests for a repository, whatever the number of files.
/// </summary>
internal static class ModelUpdates
{
    /// <param name="stored">The sha256 recorded with a stored file, null without one</param>
    /// <param name="mirrored">Whether a download of the file would come from the models host; null: as its index says</param>
    /// <param name="open">Opens a stored file, null when it is not stored whole: small files are read and compared by git's hash, the only one Hugging Face has for them</param>
    /// <param name="size">A stored file's size, null when it is not stored whole: of one whose sha256 nobody recorded, another size than the published one says enough</param>
    public static async Task<IReadOnlyList<ModelFileUpdate>> CheckAsync(string repoId, IReadOnlyList<string> files, string revision, Func<string, Task<string?>> stored, Func<string, Task<bool>>? mirrored, CancellationToken ct, Func<string, Task<Stream?>>? open = null, Func<string, Task<long?>>? size = null)
    {
        if (UserFiles.Is(repoId)) return files.Select(f => new ModelFileUpdate(f, ModelFileState.Unknown, null, null, null, null, "it is a file of the user, and nobody is asked about it")).ToArray();
        var have = new List<(string File, string? Sha, bool Mirrored)>(); bool pinned = revision.Length == 40 && revision.All(Uri.IsHexDigit);
        mirrored ??= async file => HuggingFaceClient.GetDownloadUrl(repoId, file, revision) is var url && ModelsHost.GetFallbackUrl(url) is { } twin && twin != url && await ModelsHost.PreferredUrlAsync(url).ConfigureAwait(false) == url;
        foreach (string file in files) { ct.ThrowIfCancellationRequested(); have.Add((file, await stored(file).ConfigureAwait(false), !pinned && await mirrored(file).ConfigureAwait(false))); }
        // a commit never changes
        if (pinned) return have.Select(f => new ModelFileUpdate(f.File, ModelFileState.Same, f.Sha, f.Sha, null, null, null)).ToArray();
        var (mirror, original, gits) = open != null || size != null || have.Any(f => f.Sha != null) ? await ModelsHost.AskAnewAsync(repoId, revision, have.Any(f => f.Mirrored)).WaitAsync(ct).ConfigureAwait(false) : default;
        var answers = new List<ModelFileUpdate>();
        foreach (var f in have)
        {
            var answer = Judge(f.File, f.Sha, f.Mirrored, mirror, original);
            // a file that the mirror has in another version may be older there than here: as before, that is not known
            if (answer.State == ModelFileState.Unknown && open != null && gits != null && gits.TryGetValue(f.File, out var git) && await GitHashOfStoredAsync(open, f.File, ct).ConfigureAwait(false) is { } bytes && (bytes == git.Sha256 || !f.Mirrored))
                answer = answer with { State = bytes == git.Sha256 ? ModelFileState.Same : ModelFileState.Newer, PublishedBytes = git.Bytes, PublishedAt = git.Changed, Why = null };
            // nobody knows the bytes, but there are more or fewer of them. Where the two hosts have different versions, which of them is newer stays open, as with a hash
            if (answer.State == ModelFileState.Unknown && f.Sha == null && size != null && NewSize(f.File, f.Mirrored, mirror, original) is { } next && await size(f.File).ConfigureAwait(false) is { } has && has != next)
                answer = answer with { State = ModelFileState.Newer, Why = null };
            answers.Add(answer);
        }
        return answers;
    }

    /// <summary>The size of what a download would bring now, when that is the current version for certain and its size is known.</summary>
    private static long? NewSize(string file, bool mirrored, Dictionary<string, ModelFileHash>? mirror, Dictionary<string, ModelFileHash>? original)
    {
        if (original == null || !original.TryGetValue(file, out var there)) return null; if (!mirrored) return there.Bytes;
        return mirror != null && mirror.TryGetValue(file, out var here) && here.Sha256 == there.Sha256 ? here.Bytes ?? there.Bytes : null;
    }

    /// <summary>A stored file's size from its record; null when it is not complete.</summary>
    internal static async Task<long?> SizeInAsync(IModelStore store, string key, CancellationToken ct) =>
        store is IResumableModelStore kept && await kept.GetStateAsync(key, ct).ConfigureAwait(false) is { Complete: true } state ? state.BytesWritten : null;

    /// <summary>Hugging Face keeps files of up to 10 MB in git itself; a stored copy above this is another file.</summary>
    private const int MostInGit = 64 << 20;

    private static async Task<string?> GitHashOfStoredAsync(Func<string, Task<Stream?>> open, string file, CancellationToken ct)
    {
        var stream = await open(file).ConfigureAwait(false); if (stream == null) return null;
        await using (stream.ConfigureAwait(false))
        {
            if (stream.Length > MostInGit) return ""; var bytes = new byte[stream.Length]; await stream.ReadExactlyAsync(bytes, ct).ConfigureAwait(false); return GitHash(bytes);
        }
    }

    /// <summary>Git's name for a file's bytes: the sha1 of "blob", their number, a zero and the bytes.</summary>
    internal static string GitHash(byte[] bytes)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA1); hash.AppendData(System.Text.Encoding.ASCII.GetBytes($"blob {bytes.Length}\0")); hash.AppendData(bytes); return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    /// <summary>What is read at once for <see cref="HashStoredAsync"/>; two of them are in memory at most.</summary>
    internal static int HashPartBytes = 16 << 20;

    /// <summary><see cref="IModelSource.HashStoredAsync"/> over a store.</summary>
    public static async Task<string?> HashStoredAsync(IModelStore store, string key, IProgress<long>? progress, CancellationToken ct)
    {
        if (store is not IContentIdStore ids) return null;
        if (await ids.GetContentIdAsync(key, ct).ConfigureAwait(false) is { } known) return known.Sha256;
        // no other page may replace the entry between its last byte and the record; what this page does shows in the stream, a view of the files as they were when it was opened
        IAsyncDisposable? alone = null;
        try
        {
            if (store is IExclusiveModelStore shared) while ((alone = await shared.TryHoldAsync(key, ct).ConfigureAwait(false)) == null) await Task.Delay(250, ct).ConfigureAwait(false);
            if (await ids.GetContentIdAsync(key, ct).ConfigureAwait(false) is { } meanwhile) return meanwhile.Sha256;
            var stream = await store.OpenReadAsync(key, ct).ConfigureAwait(false); if (stream == null) return null;
            await using (stream.ConfigureAwait(false))
            {
                string sha = OperatingSystem.IsBrowser() ? await InWorkerAsync(stream, progress, ct).ConfigureAwait(false) : await HereAsync(stream, progress, ct).ConfigureAwait(false);
                await ids.SetContentIdAsync(key, new ModelContentId(sha, null), ct).ConfigureAwait(false); return sha;
            }
        }
        finally { if (alone != null) await alone.DisposeAsync().ConfigureAwait(false); }
    }

    private static async Task<string> HereAsync(Stream stream, IProgress<long>? progress, CancellationToken ct)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256); var part = new byte[1 << 20]; long done = 0;
        for (int n; (n = await stream.ReadAsync(part, ct).ConfigureAwait(false)) > 0; progress?.Report(done += n)) hash.AppendData(part, 0, n);
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    /// <summary>Tests: as if no worker could be started here.</summary>
    internal static bool NoWorkers;

    // The bytes stay in Javascript: read there, hashed in a worker beside the next read. A shared worker, where a page may keep its models, cannot start one, not in Chrome either: then the same hash runs here. Never .NET's own: in a browser
    // IncrementalHash and SHA256.HashDataAsync keep the whole file in memory until the end, and a shared worker had none left at 0.5 GB (Worf, 01-01).
    private static async Task<string> InWorkerAsync(Stream stream, IProgress<long>? progress, CancellationToken ct)
    {
        if (stream is not IJSReadStream js) throw new NotSupportedException("this store's entries cannot be read in Javascript");
        Sha256Worker made; try { made = NoWorkers ? throw new NotSupportedException() : await Sha256Worker.Create().ConfigureAwait(false); } catch (NotSupportedException) { return await OnThisThreadAsync(js, stream.Length, progress, ct).ConfigureAwait(false); }
        using var sha = made; var running = Task.CompletedTask; long total = stream.Length, done = 0;
        while (done < total)
        {
            ct.ThrowIfCancellationRequested();
            using var part = await js.ReadUint8ArrayAsync((int)Math.Min(HashPartBytes, total - done), ct).ConfigureAwait(false); long n = part.Length; if (n == 0) throw new IOException($"what is stored ends at {done:N0} of {total:N0} bytes");
            await running.ConfigureAwait(false); running = sha.Append(part, true); progress?.Report(done += n);
        }
        await running.ConfigureAwait(false); return await sha.Finish().ConfigureAwait(false);
    }

    private static async Task<string> OnThisThreadAsync(IJSReadStream js, long total, IProgress<long>? progress, CancellationToken ct)
    {
        using var sha = await Sha256.Create().ConfigureAwait(false); long done = 0;
        while (done < total)
        {
            ct.ThrowIfCancellationRequested();
            // 4 MB take about 12 ms here; the thread answers others while the next ones are read
            using var part = await js.ReadUint8ArrayAsync((int)Math.Min(Math.Min(HashPartBytes, 4 << 20), total - done), ct).ConfigureAwait(false); long n = part.Length; if (n == 0) throw new IOException($"what is stored ends at {done:N0} of {total:N0} bytes");
            sha.Append(part); progress?.Report(done += n);
        }
        return sha.Finish();
    }

    internal static ModelFileUpdate Judge(string file, string? stored, bool mirrored, Dictionary<string, ModelFileHash>? mirror, Dictionary<string, ModelFileHash>? original)
    {
        ModelFileHash? here = mirror != null && mirror.TryGetValue(file, out var m) ? m : null, there = original != null && original.TryGetValue(file, out var o) ? o : null, next = mirrored ? here : there;
        ModelFileUpdate Is(ModelFileState state, string? why = null) => new(file, state, stored, next?.Sha256, next?.Bytes, next != null && next.Value.Sha256 == there?.Sha256 ? there.Value.Changed : null, why);      // the mirror knows no date: it is that of the same bytes at Hugging Face
        if (stored == null) return Is(ModelFileState.Unknown, "nothing is recorded about the stored copy's bytes (it is not stored whole, or was downloaded before that was recorded)");
        // of a mirror that is behind Hugging Face, too: a download would bring nothing else
        if (stored == here?.Sha256 && mirrored || stored == there?.Sha256) return Is(ModelFileState.Same);
        if (!mirrored) return there != null ? Is(ModelFileState.Newer) : Is(ModelFileState.Unknown, original == null ? "Hugging Face did not answer" : "Hugging Face publishes no sha256 for this file (it has one for large files only), or no longer has the file");
        // the mirror's copy can be the older one: only Hugging Face can say that it is not
        if (here == null) return Is(ModelFileState.Unknown, mirror == null ? "the models host did not answer" : "the models host publishes no sha256 for this file");
        if (there == null) return Is(ModelFileState.Unknown, original == null ? "Hugging Face did not answer, so nobody can say whether the models host's copy is newer or older" : "Hugging Face publishes no sha256 for this file, so nobody can say whether the models host's copy is newer or older");
        return here.Value.Sha256 == there.Value.Sha256 ? Is(ModelFileState.Newer) : Is(ModelFileState.Unknown, "the models host's copy is not Hugging Face's current one: the mirror has to be refreshed first");
    }
}
