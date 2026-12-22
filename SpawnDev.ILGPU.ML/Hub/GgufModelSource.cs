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
    public static async Task<Stream> OpenGgufAsync(this HubModelSource source, string repoId, string filePath, IProgress<ModelDownloadProgress>? progress, CancellationToken cancellationToken = default)
    {
        var names = GGUFSplitStream.PartNames(filePath);
        if (progress == null || names.Length == 1) return await GGUFSplitStream.OpenAsync(filePath, name => source.OpenAsync(repoId, name, progress, cancellationToken)).ConfigureAwait(false);
        long total = 0, done = 0;
        foreach (var name in names)
        {
            var size = await source.GetSizeAsync(repoId, name, cancellationToken).ConfigureAwait(false);
            if (size == null) { total = -1; break; }
            total += size.Value;
        }
        return await GGUFSplitStream.OpenAsync(filePath, async name =>
        {
            var part = await source.OpenAsync(repoId, name, new Offset(progress, done, total), cancellationToken).ConfigureAwait(false);
            done += part.Length;
            progress.Report(new ModelDownloadProgress(done, total, false));   // a cached file reports nothing by itself
            return part;
        }).ConfigureAwait(false);
    }

    private sealed class Offset(IProgress<ModelDownloadProgress> to, long before, long total) : IProgress<ModelDownloadProgress>
    {
        public void Report(ModelDownloadProgress p) => to.Report(new ModelDownloadProgress(before + p.BytesReceived, total, p.Resumed));
    }
}
