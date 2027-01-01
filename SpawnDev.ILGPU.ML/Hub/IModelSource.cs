namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>
/// Resolves a model file, addressed by repo and path, into a readable <see cref="Stream"/>.
/// </summary>
/// <remarks>
/// <para>
/// This is the TRANSPORT half of model delivery; <see cref="IModelStore"/> is the storage half. A pipeline
/// depends on this interface and therefore on no transport in particular: <see cref="HubModelSource"/>
/// serves models over plain HTTP from the hub with an OPFS cache, and <c>HubModelStream</c> serves them as
/// lazy-hash torrents. Same pipeline call, different source.
/// </para>
/// <para>
/// ⚠️ We got here by welding the pipelines to <c>HubModelStream</c>, which needs a <c>WebTorrentClient</c> -
/// so depth estimation and image generation could not be used at all without WebTorrent, and every
/// WebTorrent problem became an ML problem. The transport is a detail; it belongs behind an interface.
/// </para>
/// <para>
/// Everything is a <see cref="Stream"/> because a JS-backed stream also implements <c>IJSReadStream</c>,
/// and <c>InferenceSession</c> detects that to upload weights JS-&gt;GPU without the model entering the
/// managed heap. The interface costs nothing and admits every source.
/// </para>
/// </remarks>
public interface IModelSource
{
    /// <summary>
    /// Open a model file as a readable stream. Seekable where the transport allows it, which is what lets
    /// the ONNX reader skip past weight blobs instead of downloading them.
    /// </summary>
    /// <param name="repoId">Repository id, e.g. <c>onnx-community/depth-anything-v2-small</c>.</param>
    /// <param name="filePath">Path within the repo, e.g. <c>onnx/model.onnx</c>.</param>
    /// <param name="cancellationToken">Cancellation.</param>
    /// <returns>The stream. The caller owns and disposes it.</returns>
    Task<Stream> OpenAsync(string repoId, string filePath, CancellationToken cancellationToken = default);

    /// <summary>
    /// Fetch a SMALL file whole. For a KB-scale structure or tokenizer file - an external-data model's
    /// <c>model.onnx</c> holds only the graph, with weights in a sibling <c>model.onnx_data</c>.
    /// </summary>
    /// <remarks>
    /// 🔴 Never use this for weights. It returns the file on the .NET/WASM managed heap; that is fine for a
    /// vocab or a graph, and it is the rule-breaking OOM path for a 1.7 GB U-Net. Weights go through
    /// <see cref="OpenAsync"/>.
    /// </remarks>
    Task<byte[]> FetchBytesAsync(string repoId, string filePath, CancellationToken cancellationToken = default);

    /// <summary>
    /// The file's size in bytes WITHOUT downloading it (a cached copy's length, else what the host reports), or null when this source cannot say. For
    /// <see cref="ModelResidency.AcquireAsync"/>'s expectedBytes before a model's first load (the weight files' total). The default answers null.
    /// </summary>
    Task<long?> GetSizeAsync(string repoId, string filePath, CancellationToken cancellationToken = default) => Task.FromResult<long?>(null);

    /// <summary>
    /// The content id of the EXACT bytes <see cref="OpenAsync"/> returns for this file: <c>sha256:&lt;64 lowercase hex&gt;</c>, or null when this source cannot
    /// say (SpawnDev.Hive keys results shared between peers by it, and shares nothing for a null). For a file already held, the id recorded with that copy;
    /// for one not yet held, the id the next download will have where the host publishes one. A branch revision can move before <see cref="OpenAsync"/>,
    /// so take the id AFTER opening. The default answers null.
    /// </summary>
    Task<string?> GetContentIdAsync(string repoId, string filePath, CancellationToken cancellationToken = default) => Task.FromResult<string?>(null);

    /// <summary>
    /// Whether stored files of a repository were replaced since they were downloaded: publishers put new bytes under old names, even with the same size. The hosts are asked anew at each call (one or two small requests for a repository,
    /// so pass all of a model's files at once), nothing is downloaded and nothing stored changes. An answer for each of <paramref name="filePaths"/>, in their order; where it cannot be said, <see cref="ModelFileState.Unknown"/> with the
    /// reason. The default knows nothing.
    /// </summary>
    Task<IReadOnlyList<ModelFileUpdate>> CheckForUpdatesAsync(string repoId, IReadOnlyList<string> filePaths, CancellationToken cancellationToken = default)
        => Task.FromResult<IReadOnlyList<ModelFileUpdate>>(filePaths.Select(f => new ModelFileUpdate(f, ModelFileState.Unknown, null, null, null, null, "this source cannot say it")).ToArray());

    /// <summary>
    /// Reads a stored file through once, records its sha256 with it and gives it back (64 lowercase hex): for a file that <see cref="CheckForUpdatesAsync"/> answers <see cref="ModelFileState.Unknown"/> for because nothing is recorded about
    /// it. One that has a record gives it back unread. Null when the file is not stored whole, or this source keeps nothing. Several gigabytes take a while (in a browser a worker does it), so it is for when somebody asks for it.
    /// </summary>
    /// <param name="progress">Told how many bytes are read so far.</param>
    Task<string?> HashStoredAsync(string repoId, string filePath, IProgress<long>? progress = null, CancellationToken cancellationToken = default) => Task.FromResult<string?>(null);
}

/// <summary>
/// An <see cref="IModelSource"/> that caches into an <see cref="IModelStore"/> and can report what it
/// holds and what is downloading - enough to drive a model-management UI.
/// </summary>
/// <remarks>
/// Separate from <see cref="IModelSource"/> because not every source caches: a plain ranged-HTTP reader or
/// a local-file source delivers models without a store behind it, and forcing those to invent one would
/// make the interface a lie. A caller that wants cache state tests for this interface and degrades when it
/// is absent.
/// </remarks>
public interface ICachingModelSource : IModelSource
{
    /// <summary>The store being filled, for listing, sizing and eviction.</summary>
    IModelStore Store { get; }

    /// <summary>The store key this source uses for a repo file - so a caller can ask the store about it.</summary>
    string CacheKey(string repoId, string filePath);

    /// <summary>Downloads in flight through this source. Empty when the source does not track them.</summary>
    IReadOnlyList<ActiveModelDownload> ActiveDownloads { get; }
}
