# Content id for model files (IModelSource.GetContentIdAsync)

Asked by Lore (SpawnGen) for SpawnDev.Hive's cross-peer cache, 2026-11-29: a key on an unpinned file name lets two peers share a wrong result, so
each model must be keyed by the exact bytes `OpenAsync` returns. Agreed design (Lore, 2026-11-29); SpawnGen already does the local-file side
(`DesktopModelSource.GetContentIdAsync`: sha256 cached by path, size, mtime) and refuses to share when ML answers null.

## API

```csharp
// IModelSource, default null (like GetSizeAsync)
Task<string?> GetContentIdAsync(string repoId, string filePath, CancellationToken ct = default);   // "sha256:<64 lowercase hex>"
```

The id is for the EXACT bytes `OpenAsync` returns now. For a file not yet downloaded on a branch revision ("main"), the answer is the claim the next
download carries; a branch can move before `OpenAsync`, so callers take the id AFTER opening (SpawnGen does: models open before sampling).

## What is known today (measured 2026-11-29)

- Cache entries record the serving host's ETag. From the R2 mirror (models.spawndev.com, where almost everything comes from) that is an MD5
  (`"8bb9b1..."`, multipart `"...-37"`), NOT a sha256: unusable as the id.
- `HubModelSource` runs on revision `main`, a branch: the hub's sha256 for `main` today can describe other bytes than an older cached copy.
- The mirror publishes `<org>/<repo>/mirror-manifest.json`: `revision` (a commit) and per file `size` + `sha256`. sha256 is set for LFS files
  (the weights) and null for small git files (config.json, tokenizer.json, ...). `mirrors.json` (the index) has names only; it does not need to change.
- Hugging Face: the resolve response carries `x-linked-etag` (the LFS sha256) and `x-repo-commit`; the tree API gives `lfs.sha256` per file.

## Plan

1. **Record the claim at download time.** The store entry (OPFS sidecar, FileModelStore .meta) gains `sha256=` (and `commit=`). The downloader
   fills it from the source it actually fetched:
   - mirror: `mirror-manifest.json` for the repo (fetched once per repo per process, cached), the file's `sha256`; `commit` = its `revision`;
   - Hugging Face: `x-linked-etag` (strip quotes) on the response, `x-repo-commit`;
   - neither has one (a small git file): hash the bytes after the download completes when the file is small (<= 64 MiB): SubtleCrypto in the
     browser on the stored copy (no .NET heap), `SHA256` on the desktop.
2. **`GetContentIdAsync`** on `HubModelSource` / `HttpClientModelSource` / `RangeStreamModelSource`: a complete cached entry -> its recorded `sha256`
   (null for an entry written before this change: no proof of its bytes); not cached -> the claim the next download would carry (mirror manifest, or
   HF tree `lfs.sha256` at the revision); else null. `LocalFolderModelSource`: sha256 of the file, cached by path + size + mtime (same rule as
   SpawnGen). `HubModelStream` (WebTorrent): null for now (a v2 torrent's file root is a merkle root, not sha256 of the bytes).
3. **Optional verify pass** (`VerifyContentAsync`): hash the stored copy and compare to the recorded claim. Desktop by default; in the browser only
   on request (multi-GB SHA-256 in Wasm is too slow to do silently).
4. **Tests**: a mirrored LFS file -> the manifest's sha256, recorded on download, returned before and after; a small file -> the computed sha256
   equals a host-side hash; a legacy entry without `sha256=` -> null; a 404 -> null. Browser + desktop.

Ships after ML 5.8.43. No rush (Lore): it only gates cross-peer reuse.
