# When the storage for models is full: ML's shapes

DRAFT for Data, 2026-12-29, second version with Data's five points. Nothing of it is built. The plan it serves: SpawnDev.AI, branch data/ai-171, `Plans/when-storage-is-full.md`. All records are plain data (SpawnGen's engine moves into a worker).

```csharp
public enum WhenStoreIsFull { MakeRoom, Ask, NeverRemove }      // on the source; MakeRoom is the default = today's way. FileModelStore: Ask or NeverRemove, and NeverRemove is its default

public sealed record ModelFileRef(string Repo, string Path)
{
    public bool Optional { get; init; }                             // the host says it has no such file: the request goes on without it. A host that does not answer is an error all the same
}

/// All files of one model, for one load or one download.
public sealed record ModelRequest(string Group, IReadOnlyList<ModelFileRef> Files)
{
    public WhenStoreIsFull? WhenFull { get; init; }                 // null: the source's
    public IReadOnlyList<MayRemove>? MayRemove { get; init; }       // what the user agreed to
    public IReadOnlyDictionary<string, int>? Rank { get; init; }    // MakeRoom: by Id, the lowest goes first; who is not named has 0; among equals the longest unused first
    public bool WithoutStoring { get; init; }                       // "use it without storing it": what is not stored yet is streamed
}

/// Something in the store: a group, or a single file without a group.
public sealed record StoredModel(string Id, string? Group, IReadOnlyList<string> Keys, long Bytes, DateTimeOffset? LastUsed, bool Unfinished);
public sealed record MayRemove(string Id, DateTimeOffset? LastUsed);        // both as they were in the list the user saw

public class ModelStoreFullException : IOException                   // exists: Key, BytesHeld
{
    public string? Group { get; }
    public long? MissingBytes { get; }                              // for the WHOLE request; null when a host names no size
    public long OthersNeedBytes { get; }                            // what other running downloads still need: the app asks for the sum
    public IReadOnlyList<StoredModel> CouldGo { get; }              // the longest unused first; empty: nothing can go
    public bool Certain { get; }                                    // false: the browser only said "could not be written" (Safari)
}

public sealed record ModelRequestProgress(long Bytes, long? Total, string? File, long FileBytes, long? FileTotal, string? FileSha256, bool InAnotherTab);

public sealed record ModelsRemoved(IReadOnlyList<StoredModel> Removed, long Bytes, string? ForGroup);

public interface IModelSource                                       // each with a default, so that a source of somebody else's still compiles
{
    Task<IModelLoad> OpenAllAsync(ModelRequest request, IProgress<ModelRequestProgress>? progress = null, CancellationToken ct = default);
    Task DownloadAllAsync(ModelRequest request, IProgress<ModelRequestProgress>? progress = null, CancellationToken ct = default);      // a pull
    Task<IAsyncDisposable> NeedAsync(string group, CancellationToken ct = default);      // "I need this": taken and given back at any time, from a page or a worker
    event Action<ModelsRemoved>? Removed;
}

/// Both stores, for who downloads by itself and writes under a key of its own (SpawnDev.AI's OllamaRegistry). The source's calls end here, too.
public interface IGroupedModelStore
{
    Task AddToGroupAsync(string key, string group, CancellationToken ct = default);
    Task<ModelsRemoved> MakeRoomAsync(string group, long bytes, WhenStoreIsFull whenFull, IReadOnlyList<MayRemove>? mayRemove = null, IReadOnlyDictionary<string, int>? rank = null, CancellationToken ct = default);      // or ModelStoreFullException
    Task<IAsyncDisposable> NeedAsync(string group, CancellationToken ct = default);
}

public static class ModelGroups { public static string Of(string repo, string path, string revision = "main"); public static string OfRepo(string repo, string revision = "main"); public static string OfOllama(string model, string tag); }      // the only place that writes the names

/// The files of one load, all of ONE version, until it is disposed. Holds the group meanwhile.
public interface IModelLoad : IAsyncDisposable
{
    Task<Stream> OpenAsync(ModelFileRef file, CancellationToken ct = default);      // as often as wanted: a model read by layers opens its file for every layer
}
```

## Rules

1. **`MayRemove` removes only what it names, in its order, until there is enough**, and nothing at all when all of it together is not enough, or when one of them was used since (`LastUsed` differs) or is in use. Then the exception comes again, with a fresh list.
2. `Bytes` of a `StoredModel` is what its removal gains: a file that another group shares does not count and stays.
3. `CouldGo` leaves out what cannot go: held by `NeedAsync` or an `IModelLoad` in any tab or worker, being read, being downloaded, the old version while its update runs, and the files of the request itself.
4. A request gives its group to files that are stored already. Entries that no request ever named stay single files. Entries of the desktop store have no last use before their first one (`null`: unknown).
5. An app that never calls `NeedAsync` or `OpenAllAsync` keeps TJ's rule of 12-15 under `MakeRoom`: nothing used since the page was opened goes. `OpenAsync` of today stays as it is.
6. The exception ends the request. What has come stays, and the same request goes on from there.
7. In a browser without page locks, "in use" is known for the page itself only.
8. On the desktop, "in use" is a lock file beside the entries, open as long as it is needed, so that it goes with its program; `FileModelStore.Default()` is one folder for all programs, so the list can hold models of another program. Recording a last use never fails an open.

9. **What others still need**: the running requests of this page or worker whole; of other tabs the files they are loading now (their sidecars say total and written, their locks that they run), not files they have not begun. Only when what may go is too little for THIS request alone, nothing goes; when it is enough for this one and not for both,
   this one goes on and the other asks later.
10. `LastUsed` is in whole milliseconds everywhere, so that it survives the way to a page and back.
11. Before the first byte `MissingBytes` is what is still to be loaded, less the room where a browser really names it; after a refused write it is exact. So early it can be too much, never too little.
12. The part that sees goes into the group of the model it is opened with; several models can share it (several groups).

## The names (settled by Data and Lore, 2026-12-29)

- `ModelGroups.Of(repo, path)`: `repo@revision/` and the path without its part number (`-00001-of-00003`), and a weights file beside an ONNX graph under the graph's name: `unet/model.onnx_data`, `unet/model.onnx_data_1`, `unet/model.onnx.data`, `unet/model.data` -> `unet/model.onnx`; `model.safetensors.index.json` -> `model.safetensors`.
  Files joined with `|`: the first one's.
- `ModelGroups.OfRepo(repo)`: `repo@revision/*`, for a repository that is one model as a whole (Stable Diffusion 1.5 as ONNX). Who loads it calls this one; a path alone does not tell.
- `ModelGroups.OfOllama(model, tag)`: `ollama:model:tag`. ML's pipelines name theirs (FLUX.2 Klein with the number of bits).
- `revision` is what was asked for (`main`), never the commit it resolves to: the stores' keys hold it the same way.
- A lock on a group protects every stored file in it, whatever other groups the file has: to remove a file, ML takes ALL of its groups for itself, or leaves it.
- Who loads a model names all of its files, the small ones too (`tokenizer.json`, `config.json`), or it does not start offline one day. A part loaded only with certain settings joins the group at its first use.

## Open

- **Updates** (PLANS.md 5b): `UpdateAllAsync(IReadOnlyList<ModelRequest>)`, ONE switch for all of them (models that share a changed file change together or not at all); a file they share is loaded once. It loads the new version beside the old one and never removes a complete entry; its exception is this one. How much of it is here, and throwing it away: two calls with the group.
