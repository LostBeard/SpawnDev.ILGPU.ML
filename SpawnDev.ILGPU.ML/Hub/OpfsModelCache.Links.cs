using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>Why a file of the user that an entry links to cannot be read now (<see cref="ModelLinkException"/>).</summary>
public enum ModelLinkFault
{
    /// <summary>The browser wants to ask the user again. Only a page can, in answer to a click: <see cref="OpfsModelCache.RequestLinkPermissionAsync"/>. Then the same call again.</summary>
    PermissionNeeded,
    /// <summary>The file is another one than when it was linked (size or time of change): link it again, if it is still the model.</summary>
    Changed,
    /// <summary>The file was moved, renamed or deleted, its drive is not there, or the browser no longer knows the link.</summary>
    Gone,
}

/// <summary>An entry of <see cref="OpfsModelCache"/> is a link to a file of the user (<see cref="OpfsModelCache.LinkAsync"/>), and that file cannot be read now. Nothing is downloaded instead, and the link stays.</summary>
public sealed class ModelLinkException(string key, string fileName, ModelLinkFault fault, string message) : IOException(message)
{
    /// <summary>The entry's key in the cache.</summary>
    public string Key { get; } = key;
    /// <summary>The file's name, as the user knows it.</summary>
    public string FileName { get; } = fileName;
    /// <summary>What is in the way.</summary>
    public ModelLinkFault Fault { get; } = fault;
}

/// <summary>
/// Repository names for files of the user that come from no repository, or from one nobody knows: <c>user-file:</c> and anything behind it, for example a hash of the folder (Hugging Face has no name with a colon). Everything in this library takes such a
/// name as a repository whose files are linked in the browser's cache (<see cref="OpfsModelCache.LinkAsync"/>, key from <see cref="HubModelSource.CacheKey"/>), and never as a part of a request: what people call their files stays on their computer.
/// A file that is not linked is not found; its size, content id and newer version are unknown.
/// </summary>
public static class UserFiles
{
    /// <summary>What the name of such a repository begins with.</summary>
    public const string Prefix = "user-file:";
    /// <summary>Whether a repository name stands for files of the user.</summary>
    public static bool Is(string? repoId) => repoId != null && repoId.StartsWith(Prefix, StringComparison.Ordinal);
    // where an address is made, as the last line of defence; without the name: errors end up in logs
    internal static void NotInARequest(string? repoId) { if (Is(repoId)) throw new InvalidOperationException("A file of the user has no address on the network."); }
}

/// <summary>A linked entry: its key, the name of the user's file, and its size when it was linked.</summary>
public sealed record LinkedModelFile(string Key, string FileName, long SizeBytes);

// Entries that are files of the user: a sidecar like every entry's, with "linked" and the file's name and time of change in it, and no bytes in the cache. The file's handle is in IndexedDB, the only storage that takes one; all pages and
// workers of the origin find it there. Nothing in this class can delete such a file: the cache only ever removes what is in its own directory.
public partial class OpfsModelCache
{
    private const string LinksDb = "SpawnDev.ILGPU.ML links", LinksStore = "files";

    /// <summary>
    /// Makes a file on the user's computer an entry of this cache, without a copy: <paramref name="file"/> comes from <c>showOpenFilePicker</c>, <c>showDirectoryPicker</c> or a drop. From then on the entry counts as stored whole:
    /// <see cref="OpenCachedAsync"/> and everything above it (<see cref="HubModelSource"/>, the loaders) read the user's file, also after the page was closed, and in every worker of the origin. It takes none of the browser's storage and
    /// <see cref="TrimAsync(long, IEnumerable{string}?, CancellationToken)"/> leaves it alone. <see cref="RemoveAsync"/> ends the link; the file stays. A model in several files needs a link for each.
    /// <para>When the file cannot be read later, opening throws <see cref="ModelLinkException"/>. A key that has bytes of its own stored is refused: remove it first.</para>
    /// </summary>
    /// <param name="key">The entry's key (<see cref="HubModelSource.CacheKey"/> for a file of a repository).</param>
    /// <param name="file">The user's file. The caller keeps and disposes this object.</param>
    /// <param name="url">Where the same file could be downloaded, if it is known: it then appears among the files of its repository (<see cref="HubModelSource.ListCachedFilesAsync"/>).</param>
    /// <param name="sha256">The sha256 of its bytes (64 hex), if it is known.</param>
    /// <exception cref="ModelLinkException">The page may not read the file, or it is gone.</exception>
    public async Task LinkAsync(string key, FileSystemFileHandle file, string? url = null, string? sha256 = null, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(key); ArgumentNullException.ThrowIfNull(file);
        if (sha256 != null && (sha256.Length != 64 || !sha256.All(Uri.IsHexDigit))) throw new ArgumentException($"'{sha256}' is not a sha256 (64 hex)", nameof(sha256));
        if (file.Name.AsSpan().ContainsAny('\r', '\n')) throw new ArgumentException("a file name with a line end", nameof(file));
        await EnsureInitializedAsync().ConfigureAwait(false);
        if (_cacheDir == null) throw new InvalidOperationException("OPFS is not available, so no link can be kept. It needs a secure context (https or localhost) on a browser that supports it.");
        var gate = GetGate(key); await gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (await GetEntrySizeAsync(key).ConfigureAwait(false) >= 0) throw new InvalidOperationException($"'{key}' has bytes of its own in the cache: remove it before a file is linked in its place.");
            using var now = await ReadLinkAsync(key, file.Name, file, null).ConfigureAwait(false); long size = now.Size;
            await WithLinksAsync(true, async s => { await s.PutAsync(file, EntryId(key)); return true; }).ConfigureAwait(false);        // the handle first: a sidecar without one would be a model that is not there
            await WriteMetaAsync(key, new CacheEntryMeta { Url = url ?? "", Total = size, Received = size, Complete = true, Used = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds(), Sha256 = sha256?.ToLowerInvariant(), Linked = file.Name, LinkedModified = now.LastModified }).ConfigureAwait(false);
        }
        finally { gate.Release(); }
    }

    /// <summary>Ends a link; the user's file stays as it is. False, with nothing done: the entry is no link.</summary>
    public async Task<bool> UnlinkAsync(string key)
    {
        await EnsureInitializedAsync().ConfigureAwait(false);
        if (_cacheDir == null || await ReadMetaAsync(key).ConfigureAwait(false) is not { Linked: not null }) return false;
        await RemoveAsync(key).ConfigureAwait(false); return true;
    }

    /// <summary>All entries that are files of the user, whether they can be read now or not.</summary>
    public async Task<IReadOnlyList<LinkedModelFile>> ListLinkedAsync()
    {
        var found = new List<LinkedModelFile>(); await EnsureInitializedAsync().ConfigureAwait(false); if (_cacheDir == null) return found;
        string own = EntryId(""); string[] keys;
        try { keys = await WithLinksAsync(false, async s => { using var all = await s.GetAllKeysAsync(); return all.ToArray(); }).ConfigureAwait(false); }
        catch (Exception) { return found; }      // a browser that gives this page no IndexedDB keeps no links either, and its stored models must still be listed
        foreach (string id in keys.Where(k => k.StartsWith(own, StringComparison.Ordinal)))
            if (await ReadMetaAsync(id[own.Length..]).ConfigureAwait(false) is { Linked: { } name } meta) found.Add(new(id[own.Length..], name, meta.Total));
        return found;
    }

    /// <summary>What keeps a linked entry from being read now; null: nothing, or the entry is no link. Asks the browser, not the user.</summary>
    public async Task<ModelLinkFault?> CheckLinkAsync(string key)
    {
        await EnsureInitializedAsync().ConfigureAwait(false);
        if (_cacheDir == null || await ReadMetaAsync(key).ConfigureAwait(false) is not { Linked: not null } meta) return null;
        try { (await OpenLinkAsync(key, meta, null).ConfigureAwait(false)).Dispose(); return null; }
        catch (ModelLinkException e) { return e.Fault; }
    }

    /// <summary>
    /// Asks the user whether this page may read a linked file again (<see cref="ModelLinkFault.PermissionNeeded"/>). The browser allows the question only in a page, not in a worker, and only as the answer to a click or a key. True: it may now, and so may
    /// the workers of the page's origin. False: the user said no, or the entry is no link.
    /// </summary>
    public async Task<bool> RequestLinkPermissionAsync(string key)
    {
        using var file = await GetHandleAsync(key).ConfigureAwait(false);
        return file != null && await file.RequestPermission().ConfigureAwait(false) == FileSystemHandle.PERMISSION_GRANTED;
    }

    private Task<FileSystemFileHandle?> GetHandleAsync(string key) => WithLinksAsync(false, async s => (FileSystemFileHandle?)await s.GetAsync(EntryId(key)));
    private Task RemoveHandleAsync(string key) => WithLinksAsync(true, async s => { await s.DeleteAsync(EntryId(key)); return true; });

    /// <summary>The user's file behind a linked entry, as it is now. <paramref name="keep"/> receives its handle, for the caller to dispose.</summary>
    private async Task<SpawnDev.SpawnJS.JSObjects.File> OpenLinkAsync(string key, CacheEntryMeta meta, List<FileSystemFileHandle>? keep)
    {
        var handle = await GetHandleAsync(key).ConfigureAwait(false) ?? throw new ModelLinkException(key, meta.Linked!, ModelLinkFault.Gone, $"'{meta.Linked}' is linked, but the browser has lost the link: choose the file again.");
        try { var file = await ReadLinkAsync(key, meta.Linked!, handle, meta).ConfigureAwait(false); if (keep != null) { keep.Add(handle); handle = null; } return file; }
        finally { handle?.Dispose(); }
    }

    private static async Task<SpawnDev.SpawnJS.JSObjects.File> ReadLinkAsync(string key, string name, FileSystemFileHandle handle, CacheEntryMeta? linked)
    {
        ModelLinkException Cannot(ModelLinkFault why, string text) => new(key, name, why, text);
        ModelLinkException Ask() => Cannot(ModelLinkFault.PermissionNeeded, $"The browser wants to ask whether this page may read '{name}' again.");
        if (await handle.QueryPermission().ConfigureAwait(false) != FileSystemHandle.PERMISSION_GRANTED) throw Ask();
        SpawnDev.SpawnJS.JSObjects.File file;
        // the browser's own error is in the text and not inside the exception: NotFoundError in there means to the callers that the cache's directory is gone (IsStorageGone)
        try { file = await handle.GetFile().ConfigureAwait(false); }
        catch (JSException e) when (e.Name == "NotAllowedError") { throw Ask(); }
        catch (JSException e) { throw Cannot(ModelLinkFault.Gone, $"'{name}' cannot be read any more: it was moved, renamed or deleted, or its drive is not there ({e.Name}: {e.Message})."); }
        if (linked == null || file.Size == linked.Total && file.LastModified == linked.LinkedModified) return file;
        long size = file.Size; file.Dispose(); throw Cannot(ModelLinkFault.Changed, $"'{name}' is another file than the one that was linked ({size:N0} bytes now, {linked.Total:N0} then): link it again if it is still the model.");
    }

    private static async Task<T> WithLinksAsync<T>(bool write, Func<IDBObjectStore<string, FileSystemFileHandle>, Task<T>> work)
    {
        using var db = await IDBDatabase.OpenAsync(LinksDb, 1, e =>
        {
            using var request = e.Target; using var made = request.Result;
            if (!made.ObjectStoreNames.Contains(LinksStore)) made.CreateObjectStore<string, FileSystemFileHandle>(LinksStore).Dispose();
        });
        try { using var t = db.Transaction(LinksStore, write); using var store = t.ObjectStore<string, FileSystemFileHandle>(LinksStore); return await work(store); }
        finally { db.Close(); }
    }
}
