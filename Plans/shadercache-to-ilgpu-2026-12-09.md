# ML ShaderCacheStore -> SpawnDev.ILGPU.PersistentShaderCache (2026-12-09, waits for ILGPU 5.4.68 stable)

Data lifted ML's ShaderCacheStore into SpawnDev.ILGPU 5.4.68 (`SpawnDev.ILGPU.PersistentShaderCache`, opt-in, off by default): OPFS, the same keying, ONE store for
every library on the page (SpawnGen loads Codecs + ML + its own kernels), the file streamed both ways in 1 MB pieces, import awaited inside
WebGPUAccelerator.CreateAsync when enabled (or `ImportOnceAsync()` before loading kernels), misses noted by ILGPU itself (`NoteMiss`) and exported in the background.
With both stores on, a page writes two files of the same set: ML must retire its own.

## Plan (when 5.4.68 is stable on nuget.org)

1. ML -> SpawnDev.ILGPU 5.4.68 (ML + ML.Kernels csproj).
2. `ShaderCacheStore` becomes a thin [Obsolete-free] forwarder kept for source compatibility:
   - `Enabled` (default `OperatingSystem.IsBrowser()`, as today) sets `PersistentShaderCache.Enabled`, so ML keeps its on-by-default behaviour in the browser.
   - `ImportOnceAsync(acc)`: when it applies (browser WebGPU), set `PersistentShaderCache.Enabled = Enabled` and `await PersistentShaderCache.ImportOnceAsync()` (ML calls it
     before loading kernels everywhere, so apps that create the accelerator before ML runs still get the import).
   - `NoteRun`: no-op (ILGPU notes misses itself).
   - `LastImported` / `LastImportBytes` / `LastImportMs` / `LastExportBytes` / `MaxBytes` / `ExportQuietMs` / `FirstExportQuietMs` / `FlushAsync` / `ClearAsync` / `Key`: forward.
   - Delete ML's own OPFS read / write code.
3. Tests: ShaderCacheStore_RoundTrip_ReturnVisitImportsEveryKernel and the ColdStart_* set on WebGPU (run 19's), and a check that only ONE store file exists after a
   round trip (the point of the change). Then the next ML release.
