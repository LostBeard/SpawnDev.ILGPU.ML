namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>
/// An <see cref="IModelSource"/> over a local folder (desktop: a model set that was exported or downloaded to disk). The repo id is ignored; a file path is read relative to the folder
/// (an absolute path is used as it is, so an empty folder lets the caller name whole paths). Streams are seekable file streams.
/// </summary>
public sealed class LocalFolderModelSource : IModelSource
{
    private readonly string _root;

    public LocalFolderModelSource(string root) => _root = root ?? "";

    private string Resolve(string filePath) => Path.Combine(_root, filePath.Replace('/', Path.DirectorySeparatorChar));

    public Task<Stream> OpenAsync(string repoId, string filePath, CancellationToken cancellationToken = default)
        => Task.FromResult<Stream>(new FileStream(Resolve(filePath), FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16, FileOptions.Asynchronous | FileOptions.RandomAccess));

    public Task<byte[]> FetchBytesAsync(string repoId, string filePath, CancellationToken cancellationToken = default)
        => File.ReadAllBytesAsync(Resolve(filePath), cancellationToken);

    /// <summary>The file's length; null when it does not exist.</summary>
    public Task<long?> GetSizeAsync(string repoId, string filePath, CancellationToken cancellationToken = default)
    {
        var info = new FileInfo(Resolve(filePath));
        return Task.FromResult<long?>(info.Exists ? info.Length : null);
    }

    /// <summary>True when the file exists (a source for the tests and examples to skip cleanly when a model set is absent).</summary>
    public bool Exists(string filePath) => File.Exists(Resolve(filePath));

    // sha256 by (full path, length, last write): a file is hashed once until it changes
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<(string Path, long Length, DateTime Written), string> s_hashes = new();

    /// <summary>The sha256 of the file on disk (<c>sha256:&lt;hex&gt;</c>), hashed once per path, length and last write time; null when it does not exist.</summary>
    public async Task<string?> GetContentIdAsync(string repoId, string filePath, CancellationToken cancellationToken = default)
    {
        var info = new FileInfo(Resolve(filePath));
        if (!info.Exists) return null;
        var k = (info.FullName, info.Length, info.LastWriteTimeUtc);
        if (s_hashes.TryGetValue(k, out var known)) return known;
        await using var fs = new FileStream(info.FullName, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20, FileOptions.Asynchronous | FileOptions.SequentialScan);
        var id = "sha256:" + Convert.ToHexStringLower(await System.Security.Cryptography.SHA256.HashDataAsync(fs, cancellationToken).ConfigureAwait(false));
        s_hashes[k] = id;
        return id;
    }
}
