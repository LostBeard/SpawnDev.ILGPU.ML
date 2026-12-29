using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>Opening GGUF models from an <see cref="IModelSource"/>, in one file or split into several.</summary>
public static class GgufModelSource
{
    /// <summary>
    /// Open a GGUF model by the name of its file; for a split model (<c>name-00001-of-00003.gguf</c>) by the name of any one of its files: all of them
    /// are opened, one after another, and returned as one stream (<see cref="GGUFSplitStream"/>) for <c>CreateFromGGUFStreamAsync</c>, <c>GgufGenerator</c>
    /// and the other stream loaders. From a caching source every file is its own cache entry, so an interrupted download continues with the file it was in.
    /// The caller owns the stream; it must stay open while the model is in use when <see cref="InferenceSession.ReadsGgufSource"/> says so.
    /// </summary>
    public static Task<Stream> OpenGgufAsync(this IModelSource source, string repoId, string filePath, CancellationToken cancellationToken = default)
        => GGUFSplitStream.OpenAsync(filePath, name => source.OpenAsync(repoId, name, cancellationToken));

    /// <summary><see cref="OpenGgufAsync(IModelSource, string, string, CancellationToken)"/> with progress over the whole model: the bytes of all files, of all files' total
    /// (-1 while the host does not give every size).</summary>
    public static Task<Stream> OpenGgufAsync(this HubModelSource source, string repoId, string filePath, IProgress<ModelDownloadProgress>? progress, CancellationToken cancellationToken = default) =>
        source.OpenGgufAsync(repoId, filePath, progress, false, cancellationToken);

    /// <summary>The same; <paramref name="mustStore"/>: for a large model, or one whose experts stay in its file: it fails with <see cref="ModelStoreFullException"/> or <see cref="ModelStoreWriteException"/> when the browser's storage takes
    /// no more. What is stored by then stays (<see cref="GetStoredAsync"/>), and the next call goes on from there.</summary>
    public static async Task<Stream> OpenGgufAsync(this HubModelSource source, string repoId, string filePath, IProgress<ModelDownloadProgress>? progress, bool mustStore, CancellationToken cancellationToken)
    {
        var names = GGUFSplitStream.PartNames(filePath);
        if (progress == null || names.Length == 1) return await GGUFSplitStream.OpenAsync(filePath, name => source.OpenAsync(repoId, name, progress, mustStore, cancellationToken)).ConfigureAwait(false);
        long total = 0, done = 0;
        foreach (var name in names)
        {
            var size = await source.GetSizeAsync(repoId, name, cancellationToken).ConfigureAwait(false);
            if (size == null) { total = -1; break; }
            total += size.Value;
        }
        return await GGUFSplitStream.OpenAsync(filePath, async name =>
        {
            var part = await source.OpenAsync(repoId, name, new Offset(progress, done, total), mustStore, cancellationToken).ConfigureAwait(false);
            done += part.Length;
            progress.Report(new ModelDownloadProgress(done, total, false));   // a cached file reports nothing by itself
            return part;
        }).ConfigureAwait(false);
    }

    /// <summary>
    /// What a model needs, before it is downloaded: its header is read from the stored copy, or with ranged requests from the host (the header only: it holds the vocabulary, some MB). Any file of a split model stands for all of them.
    /// </summary>
    /// <exception cref="NotSupportedException">The model is not built here: <see cref="GetSupportAsync"/> says so without an exception.</exception>
    /// <param name="passes">For a looped model (Dory 2.0): the number of passes it will be loaded with. Fewer need less memory. Null = as the file says.</param>
    /// <param name="drafts">Count the model's draft block too, if it has one: it is loaded by default on CUDA.</param>
    public static async Task<ModelNeeds> GetNeedsAsync(this HubModelSource source, string repoId, string filePath, int contextTokens = 4096, CancellationToken cancellationToken = default, int? passes = null, bool drafts = false)
    {
        var (model, bytes) = await source.GetHeaderAsync(repoId, filePath, cancellationToken).ConfigureAwait(false); model.ChoosePasses(passes); return ModelNeeds.Of(model, bytes, contextTokens, drafts: drafts);
    }

    /// <summary>Whether a model runs here at all, and with which engine, before it is downloaded: from its header, like <see cref="GetNeedsAsync"/>.</summary>
    public static async Task<GgufSupport> GetSupportAsync(this HubModelSource source, string repoId, string filePath, CancellationToken cancellationToken = default)
    {
        var (model, bytes) = await source.GetHeaderAsync(repoId, filePath, cancellationToken).ConfigureAwait(false); return GgufSupport.Of(model, bytes);
    }

    private static async Task<(GGUFModel Model, long Bytes)> GetHeaderAsync(this HubModelSource source, string repoId, string filePath, CancellationToken cancellationToken)
    {
        await using var file = await GGUFSplitStream.OpenAsync(filePath, async name => await source.Store.OpenReadAsync(source.CacheKey(repoId, name), cancellationToken).ConfigureAwait(false)
            ?? (Stream)await source.OpenForInspectionAsync(repoId, name, cancellationToken).ConfigureAwait(false)).ConfigureAwait(false);
        return (await GGUFParser.ParseHeaderAsync(file, cancellationToken).ConfigureAwait(false), file.Length);
    }

    /// <summary>The bytes of a model that this browser stores, of all its files and also of a download that was not finished; Complete when nothing is missing.</summary>
    public static async Task<(long Bytes, bool Complete)> GetStoredAsync(this HubModelSource source, string repoId, string filePath, CancellationToken cancellationToken = default)
    {
        long bytes = 0; bool complete = true;
        foreach (var name in GGUFSplitStream.PartNames(filePath)) { var state = await source.Cache.GetStateAsync(source.CacheKey(repoId, name), cancellationToken).ConfigureAwait(false); bytes += state.BytesWritten; complete &= state.Complete; }
        return (bytes, complete);
    }

    /// <summary>
    /// <see cref="GetNeedsAsync"/> and <see cref="GetSupportAsync"/> held against this browser and <paramref name="accelerator"/>: whether the model runs here at all, what is stored already, the room there is, and what speaks against it, in words, before anything is downloaded.
    /// Not covered: how much device memory is free. WebGPU does not say, and it is measured when the model is loaded (<see cref="DeviceRoom"/>). Only of an iPhone and an iPad it is known how much a page gets at most (<see cref="BrowserModelFit.TooLarge"/>).
    /// </summary>
    /// <param name="passes">For a looped model (Dory 2.0): the number of passes it will be loaded with. Fewer need less memory. Null = as the file says.</param>
    public static async Task<BrowserModelFit> GetFitAsync(this HubModelSource source, string repoId, string filePath, global::ILGPU.Runtime.Accelerator? accelerator = null, int contextTokens = 4096, CancellationToken cancellationToken = default, int? passes = null)
    {
        var (model, size) = await source.GetHeaderAsync(repoId, filePath, cancellationToken).ConfigureAwait(false); model.ChoosePasses(passes); var support = GgufSupport.Of(model, size);
        var needs = support.Runs ? ModelNeeds.Of(model, size, contextTokens) : ModelNeeds.OfSizes(model, size, contextTokens);
        if (!await source.Cache.IsAvailableAsync().ConfigureAwait(false))
            return new BrowserModelFit(needs, 0, false, null, "This browser gives the page no storage, and a model has to be stored to run. Some browsers do that in a private window: try an ordinary one.") { Support = support };
        var (bytes, complete) = await source.GetStoredAsync(repoId, filePath, cancellationToken).ConfigureAwait(false);
        // The estimate comes after the look into the storage, on purpose: a Firefox that has stored nothing names exactly 10 GiB, the number Chrome always names, and would count as "does not say". Once the storage's folder was asked for,
        // 491,520 bytes are used there (measured in Firefox 157), and the number is a limit.
        var fit = BrowserModelFit.Of(needs, bytes, complete, await source.GetStorageEstimateAsync().ConfigureAwait(false), accelerator?.AcceleratorType, WebKitDevices.Here(accelerator?.MaxBufferLengthInBytes)) with { Support = support };
        return support.Runs ? fit : fit with { Problem = support.Text };
    }

    /// <summary>Removes a model from this browser's storage: all its files, and what an unfinished download left. Close the model first. Returns the bytes that were stored.</summary>
    public static async Task<long> RemoveGgufAsync(this HubModelSource source, string repoId, string filePath, CancellationToken cancellationToken = default)
    {
        var (bytes, _) = await source.GetStoredAsync(repoId, filePath, cancellationToken).ConfigureAwait(false);
        foreach (var name in GGUFSplitStream.PartNames(filePath)) await source.Cache.RemoveAsync(source.CacheKey(repoId, name)).ConfigureAwait(false);
        return bytes;
    }

    private sealed class Offset(IProgress<ModelDownloadProgress> to, long before, long total) : IProgress<ModelDownloadProgress>
    {
        public void Report(ModelDownloadProgress p) => to.Report(p with { BytesReceived = before + p.BytesReceived, TotalBytes = total });
    }
}
