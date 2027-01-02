namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>One entry in an <see cref="IModelStore"/>.</summary>
/// <param name="Key">The key the entry is stored under.</param>
/// <param name="SizeBytes">Bytes currently held for this entry (a partial entry is smaller than its total).</param>
/// <param name="Complete">False when the entry is a partial - resumable, but NOT usable.</param>
public readonly record struct ModelStoreEntry(string Key, long SizeBytes, bool Complete)
{
    /// <summary>The name of the user's own file that this entry links to (<see cref="OpfsModelCache.LinkAsync"/>): it takes none of the store's space, and removing the entry leaves it. Null: the bytes are in the store.</summary>
    public string? LinkedFile { get; init; }
}

/// <summary>
/// Stores model files by key and hands them back as a <see cref="Stream"/>, wherever they came from.
/// </summary>
/// <remarks>
/// <para>
/// <b>Why the currency is <see cref="Stream"/>.</b> Everything moves as a <c>Stream</c> because a
/// JS-backed stream also implements <c>IJSReadStream</c> / <c>IJSWriteStream</c>, and
/// <c>JSReadStreamBase</c> OVERRIDES <see cref="Stream.CopyToAsync(Stream, int, CancellationToken)"/> to
/// pump <c>Uint8Array</c> chunks JS-side whenever the destination is an <c>IJSWriteStream</c>, falling back
/// to the managed path otherwise. So <c>await source.CopyToAsync(destination)</c> is zero-copy when both
/// ends are JS-side and still correct for a <c>FileStream</c> or a <c>MemoryStream</c>. A plain
/// <c>Stream</c> parameter therefore costs nothing and buys every source.
/// </para>
/// <para>
/// <b>Why this interface exists at all.</b> Model delivery was built directly on WebTorrent, so a consumer
/// could not get a model without a <c>WebTorrentClient</c> - the transport had been welded to the storage.
/// The store does not know or care whether the bytes arrived over HTTP from the hub, out of a torrent, off
/// local disk, or from a file the user picked. It takes a <c>Stream</c> and a key.
/// </para>
/// </remarks>
public interface IModelStore
{
    /// <summary>True when <paramref name="key"/> is present AND complete - i.e. usable without a network.</summary>
    /// <remarks>A partial entry reports false: it is resumable, not usable. Reporting a half-downloaded
    /// model as present is how a truncated file reaches a parser and fails as a confusing format error.</remarks>
    Task<bool> ExistsAsync(string key, CancellationToken cancellationToken = default);

    /// <summary>
    /// Open a complete entry for reading, or null when it is absent or incomplete. The caller disposes it.
    /// </summary>
    /// <remarks>In a browser store this is an <c>IJSReadStream</c>, which is what lets
    /// <c>InferenceSession.CreateFromOnnxStreamAsync</c> upload each weight JS-&gt;GPU without the model
    /// entering the .NET/WASM managed heap.</remarks>
    Task<Stream?> OpenReadAsync(string key, CancellationToken cancellationToken = default);

    /// <summary>
    /// Store <paramref name="source"/> under <paramref name="key"/>, replacing any existing entry, and mark
    /// it complete. The caller owns <paramref name="source"/> and disposes it.
    /// </summary>
    /// <remarks>
    /// The copy goes through <see cref="Stream.CopyToAsync(Stream, int, CancellationToken)"/>, so a JS-side
    /// source into a JS-side store never touches the managed heap. This is the "store it wherever it came
    /// from" entry point: a torrent stream, an HTTP response, a picked file and a <c>MemoryStream</c> all
    /// arrive the same way.
    /// </remarks>
    /// <param name="key">Key to store under.</param>
    /// <param name="source">The bytes. Read from its current position to its end.</param>
    /// <param name="progress">Optional progress; <c>TotalBytes</c> is -1 when the source length is unknown.</param>
    /// <param name="cancellationToken">Cancels the copy. A cancelled put leaves no complete entry.</param>
    Task PutAsync(string key, Stream source, IProgress<ModelDownloadProgress>? progress = null,
        CancellationToken cancellationToken = default);

    /// <summary>Delete a single entry and any bookkeeping that belongs to it.</summary>
    /// <remarks>Must remove the entry's sidecar/metadata too. Deleting only the payload leaves an orphan
    /// that later reads as a phantom entry, and a store that accumulates those cannot be managed.</remarks>
    Task RemoveAsync(string key, CancellationToken cancellationToken = default);

    /// <summary>
    /// Every entry, with its real on-disk size and whether it is complete - enough to drive a
    /// cache-management UI without a second call per row.
    /// </summary>
    /// <remarks>Sizes are what the store actually holds, so a partial entry reports its partial size. A UI
    /// showing a half-downloaded model at its FULL size would be lying about reclaimable space.</remarks>
    Task<IReadOnlyList<ModelStoreEntry>> ListAsync(CancellationToken cancellationToken = default);

    /// <summary>Total bytes held by the store, bookkeeping included.</summary>
    Task<long> GetTotalSizeAsync(CancellationToken cancellationToken = default);

    /// <summary>Delete every entry, including partials and their bookkeeping.</summary>
    Task ClearAsync(CancellationToken cancellationToken = default);
}

/// <summary>What a store knows about an entry, including a partial one.</summary>
/// <param name="Exists">An entry (complete or partial) is present.</param>
/// <param name="Complete">The entry is whole and safe to serve.</param>
/// <param name="BytesWritten">Bytes the store has CONFIRMED on disk - the resume point, never a buffered count.</param>
/// <param name="TotalBytes">Expected final size, or -1 when unknown.</param>
/// <param name="SourceRef">Where the bytes came from (a URL), or null/empty when they were handed in directly.</param>
/// <param name="ETag">Origin validator recorded at download time, for <c>If-Range</c> on resume.</param>
public readonly record struct ModelStoreState(
    bool Exists, bool Complete, long BytesWritten, long TotalBytes, string? SourceRef, string? ETag);

/// <summary>The content id recorded for a complete entry: the sha256 of its bytes (64 lowercase hex) and, when known, the source commit they came from.</summary>
/// <param name="Sha256">The bytes' sha256, 64 lowercase hex.</param>
/// <param name="Commit">The source revision (a git commit) the bytes came from, or null.</param>
public readonly record struct ModelContentId(string Sha256, string? Commit)
{
    /// <summary>The id as callers key by it: <c>sha256:&lt;64 hex&gt;</c>.</summary>
    public string Id => "sha256:" + Sha256;
}

/// <summary>
/// A store that can record which bytes an entry holds (for <see cref="IModelSource.GetContentIdAsync"/>; SpawnDev.Hive keys shared results by it).
/// </summary>
/// <remarks>
/// The id belongs to the bytes, so it is dropped whenever the entry changes: every <see cref="IResumableModelStore.SetStateAsync"/> writes the entry's
/// record without it, and only <see cref="SetContentIdAsync"/> on a COMPLETE entry adds it back. A partial, a resumed or a restarted download therefore
/// never carries an id that described other bytes.
/// </remarks>
public interface IContentIdStore
{
    /// <summary>The recorded content id of a complete entry, or null (absent, partial, or never recorded).</summary>
    Task<ModelContentId?> GetContentIdAsync(string key, CancellationToken cancellationToken = default);

    /// <summary>Record the content id of a complete entry (ignored for an absent or partial one).</summary>
    Task SetContentIdAsync(string key, ModelContentId id, CancellationToken cancellationToken = default);
}

/// <summary>
/// A store that remembers of an entry that its bytes were not compared yet with the sha256 that is published for them. An app that is ended, or a site that gives no answer, between the last byte and the comparison then leaves an
/// entry that says so, and the next open compares it. An entry without the mark is taken as it is: it was compared, or comes from a version that did not mark anything. A store without this interface compares once, or never.
/// </summary>
public interface IUncomparedStore
{
    /// <summary>The mark of an entry whose bytes are not hashed yet: what compares them reads the whole entry first.</summary>
    public const string NotHashed = "?";

    /// <summary>
    /// Marks an entry: with the sha256 of its bytes, with <see cref="NotHashed"/>, or with null when the comparison is settled. Called BEFORE the entry becomes complete, and <see cref="IResumableModelStore.SetStateAsync"/> keeps the
    /// mark when it makes the entry complete; any other call of it drops the mark. Ignored when there is no entry.
    /// </summary>
    Task SetUncomparedAsync(string key, string? sha256, CancellationToken cancellationToken = default);

    /// <summary>The mark of a complete entry, or null.</summary>
    Task<string?> GetUncomparedAsync(string key, CancellationToken cancellationToken = default);
}

/// <summary>
/// A store in a browser that keeps, with a download that is not finished, how far its sha256 has come (<see cref="SpawnDev.SpawnJS.Toolbox.Sha256Worker.ExportState"/>), so that the hash can go on where the download goes on.
/// </summary>
/// <remarks>
/// Several states, because a download may go on before the newest one: from what is durable. <see cref="IResumableModelStore.SetStateAsync"/> keeps those up to its <c>bytesWritten</c> and drops all when the entry is complete or
/// starts at 0. Only the download itself may call <see cref="AddHashStateAsync"/>, between its other calls for the entry, never beside them.
/// </remarks>
public interface IHashStateStore : IUncomparedStore
{
    /// <summary>The states kept for an entry that is not complete, in any order; empty for any other.</summary>
    Task<IReadOnlyList<byte[]>> GetHashStatesAsync(string key, CancellationToken cancellationToken = default);

    /// <summary>Keeps one more state (ignored when there is no entry, or a complete one). The store drops those that are too old to be needed.</summary>
    Task AddHashStateAsync(string key, byte[] state, CancellationToken cancellationToken = default);

    /// <summary>Up to <paramref name="count"/> bytes at <paramref name="offset"/> of what is durable of an entry, complete or not; fewer at the end of a part file, none behind the end. The bytes stay in Javascript, in a buffer of
    /// their own.</summary>
    Task<SpawnDev.SpawnJS.JSObjects.Uint8Array> ReadStoredAsync(string key, long offset, int count, CancellationToken cancellationToken = default);
}

/// <summary>
/// A store that can be written INCREMENTALLY, so an interrupted transfer resumes instead of restarting.
/// </summary>
/// <remarks>
/// <para>
/// This is what lets the transport and the storage be separate things. A downloader needs three
/// store-shaped capabilities and nothing more: ask what is already here, open a writer positioned at the
/// resume point, and record what landed. It does not need to know the store is OPFS, and the store does not
/// need to know the bytes arrived over HTTP.
/// </para>
/// <para>
/// 🔴 <see cref="ModelStoreState.BytesWritten"/> must be what is DURABLE, never what has merely been
/// received. A resume trusts it, so counting buffered-but-unwritten bytes there corrupts the file at the
/// seam.
/// </para>
/// </remarks>
public interface IResumableModelStore : IModelStore
{
    /// <summary>What the store holds for <paramref name="key"/>, including a partial entry.</summary>
    Task<ModelStoreState> GetStateAsync(string key, CancellationToken cancellationToken = default);

    /// <summary>
    /// Open <paramref name="key"/> for writing positioned at <paramref name="startOffset"/>, discarding
    /// anything already stored beyond it. Pass 0 to start over. The caller disposes the stream.
    /// </summary>
    /// <remarks>Truncating is deliberate rather than merely seeking: bytes past the confirmed resume point
    /// were never acknowledged, and keeping them would leave unverified data inside a file that later
    /// reports itself complete.</remarks>
    Task<Stream> OpenWriteAsync(string key, long startOffset, CancellationToken cancellationToken = default);

    /// <summary>
    /// Record an entry's state. Call with <paramref name="complete"/> false to checkpoint a resume point
    /// mid-transfer, and true exactly once the whole file is durable.
    /// </summary>
    Task SetStateAsync(string key, string sourceRef, long totalBytes, long bytesWritten, bool complete,
        string? etag, CancellationToken cancellationToken = default);
}

/// <summary>
/// A store that several pages (tabs) or processes use at the same time, and that can give an entry to one of them alone.
/// </summary>
/// <remarks>Without it a second tab that loads the same model writes parts the first one has stored already, under the first one's open model, and sets its entry back to "not complete".</remarks>
public interface IExclusiveModelStore
{
    /// <summary>
    /// Takes <paramref name="key"/> for writing or removing it until the result is disposed. Null, at once: another page has it. A page that ends gives back what it holds. The same store object can take an entry it holds already.
    /// </summary>
    Task<IAsyncDisposable?> TryHoldAsync(string key, CancellationToken cancellationToken = default);
}
