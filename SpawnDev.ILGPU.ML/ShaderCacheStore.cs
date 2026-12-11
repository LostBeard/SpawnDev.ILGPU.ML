using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;

namespace SpawnDev.ILGPU.ML;

/// <summary>
/// Keeps the WebGPU shaders ILGPU generated in one visit for the next. Since 2026-12-09 this is a thin front for SpawnDev.ILGPU's own store,
/// <see cref="global::SpawnDev.ILGPU.PersistentShaderCache"/> (5.4.68: ML's store lifted into ILGPU by Data), so a page that loads several SpawnDev libraries
/// (SpawnGen: Codecs + ML + its own kernels) keeps ONE store instead of one per library writing the same set. The API is unchanged; every member forwards.
/// MEASURED with ML's original store (RTX 4070, Chrome, MobileNetV2): a fresh accelerator's first run 279-326 ms with the cache cleared, 45-60 ms with the previous
/// export imported; (Lore, RTX 2060, Chrome) 341 kernels / 14.5 MB imported in 650 ms against ~35 ms a kernel to generate.
/// </summary>
/// <remarks>
/// <para>On by default in the browser on WebGPU (<see cref="Enabled"/>, as before): ML turns ILGPU's store on and imports it before its kernels load, so an app
/// that created its accelerator before ML ran still gets the import. ILGPU notes new shaders itself and rewrites the store in the background.</para>
/// <para>STALENESS. ILGPU keys the store by its own build and the entry assembly's build, and stamps every entry with its kernel's source, so a kernel changed in any
/// library is regenerated (ML's old key covered only ML, ML.Kernels and the entry assembly).</para>
/// </remarks>
public static class ShaderCacheStore
{
    /// <summary>On by default in the browser. Off: ML neither turns ILGPU's store on nor imports it (an app may still enable
    /// <see cref="global::SpawnDev.ILGPU.PersistentShaderCache"/> itself).</summary>
    public static bool Enabled
    {
        get => _enabled;
        set
        {
            _enabled = value;
            // off again: undo what ML turned on (an app that enabled ILGPU's store itself keeps it)
            if (!value && _turnedOn) { global::SpawnDev.ILGPU.PersistentShaderCache.Enabled = false; _turnedOn = false; }
        }
    }
    private static bool _enabled = OperatingSystem.IsBrowser();
    private static bool _turnedOn;

    /// <summary>The OPFS directory ML's own store used before 2026-12-09; removed once per page (its files can never be imported again).</summary>
    public const string DirectoryName = "ilgpu-ml-shaders";

    /// <summary>Kernels the last import registered (ILGPU's store).</summary>
    public static int LastImported => global::SpawnDev.ILGPU.PersistentShaderCache.LastImported;
    /// <summary>The last export's size in bytes (ILGPU's store).</summary>
    public static int LastExportBytes => (int)global::SpawnDev.ILGPU.PersistentShaderCache.LastExportBytes;
    /// <summary>The last import's file size (ILGPU's store).</summary>
    public static long LastImportBytes => global::SpawnDev.ILGPU.PersistentShaderCache.LastImportBytes;
    /// <summary>The last import's time (ILGPU's store).</summary>
    public static double LastImportMs => global::SpawnDev.ILGPU.PersistentShaderCache.LastImportMs;
    /// <summary>The store's file name (ILGPU's store).</summary>
    public static string Key => global::SpawnDev.ILGPU.PersistentShaderCache.Key;

    /// <summary>How long no new shaders must appear before the store is rewritten (ILGPU's store).</summary>
    public static int ExportQuietMs { get => global::SpawnDev.ILGPU.PersistentShaderCache.ExportQuietMs; set => global::SpawnDev.ILGPU.PersistentShaderCache.ExportQuietMs = value; }
    /// <summary>The quiet period before a page's first export (ILGPU's store).</summary>
    public static int FirstExportQuietMs { get => global::SpawnDev.ILGPU.PersistentShaderCache.FirstExportQuietMs; set => global::SpawnDev.ILGPU.PersistentShaderCache.FirstExportQuietMs = value; }
    /// <summary>The largest store written (ILGPU's store).</summary>
    public static int MaxBytes { get => (int)global::SpawnDev.ILGPU.PersistentShaderCache.MaxBytes; set => global::SpawnDev.ILGPU.PersistentShaderCache.MaxBytes = value; }

    private static bool Applies(Accelerator accelerator) => Enabled && OperatingSystem.IsBrowser() && accelerator.AcceleratorType == AcceleratorType.WebGPU;
    private static Task? _legacyCleanup;

    /// <summary>Turns ILGPU's store on and imports it once per page (later calls return the same task); a failure is logged by ILGPU and ignored.</summary>
    /// <summary>
    /// After the stored shaders' import, build their WebGPU pipelines in parallel in the background (SpawnDev.ILGPU's PrecompileStoredShadersAsync: the shaders the previous
    /// visit used). 12-11 (Lore, Chrome on an RTX 2060): even with every shader stored, SD 1.5's first UNet call took 6.6-7.6 s, ~5.8 s of it the GPU process building
    /// pipelines one by one on first use. Default on; settable.
    /// </summary>
    public static bool PrecompileStoredPipelines { get; set; } = true;
    /// <summary>The pipelines the last warm-up asked for (0 before one ran).</summary>
    public static int LastPrecompiled { get; private set; }
    /// <summary>The last warm-up's import wait and pipeline-build wait, in ms (diagnostics: the first run awaits both).</summary>
    public static double LastWarmImportMs { get; private set; }
    /// <inheritdoc cref="LastWarmImportMs"/>
    public static double LastWarmPrecompileMs { get; private set; }
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Accelerator, Task> _warm = new();

    /// <summary>
    /// <see cref="ImportOnceAsync"/>, then (WebGPU, <see cref="PrecompileStoredPipelines"/>) the stored shaders' pipelines built in parallel, once per accelerator. Sessions start it
    /// while the model loads; the first run awaits it, so its dispatches find their pipelines ready instead of building each on first use.
    /// </summary>
    public static Task WarmOnceAsync(Accelerator accelerator)
    {
        if (!Applies(accelerator) || !PrecompileStoredPipelines || accelerator is not global::SpawnDev.ILGPU.WebGPU.WebGPUAccelerator web) return ImportOnceAsync(accelerator);
        lock (_warm)
        {
            if (_warm.TryGetValue(accelerator, out var t)) return t;
            t = WarmAsync(web);
            _warm.Add(accelerator, t);
            return t;
        }
        static async Task WarmAsync(global::SpawnDev.ILGPU.WebGPU.WebGPUAccelerator w)
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            await ImportOnceAsync(w).ConfigureAwait(false);
            LastWarmImportMs = sw.Elapsed.TotalMilliseconds; sw.Restart();
            try { LastPrecompiled = await w.PrecompileStoredShadersAsync().ConfigureAwait(false); LastWarmPrecompileMs = sw.Elapsed.TotalMilliseconds; }
            catch (Exception e) { Console.WriteLine($"[ShaderCacheStore] pipeline warm-up failed (first dispatches build them instead): {e.Message}"); }
        }
    }

    public static Task ImportOnceAsync(Accelerator accelerator)
    {
        if (!Applies(accelerator)) return Task.CompletedTask;
        if (!global::SpawnDev.ILGPU.PersistentShaderCache.Enabled) { global::SpawnDev.ILGPU.PersistentShaderCache.Enabled = true; _turnedOn = true; }
        _legacyCleanup ??= RemoveLegacyStoreAsync();
        return global::SpawnDev.ILGPU.PersistentShaderCache.ImportOnceAsync();
    }

    // ML's own store (before 12-09) lived in its own OPFS directory under a different key: nothing can import those files again
    private static async Task RemoveLegacyStoreAsync()
    {
        try
        {
            var legacy = new OpfsModelCache(SpawnDev.SpawnJS.SpawnJSRuntime.Instance!) { CacheDirectoryName = DirectoryName };
            await ((IModelStore)legacy).ClearAsync().ConfigureAwait(false);
        }
        catch { /* best effort: an old file left behind only costs space */ }
    }

    /// <summary>Kept for compatibility: ILGPU notes new shaders itself, so this does nothing.</summary>
    public static void NoteRun(Accelerator accelerator) { }

    /// <summary>Waits for a background export in progress (ILGPU's store).</summary>
    public static Task FlushAsync() => global::SpawnDev.ILGPU.PersistentShaderCache.FlushAsync();

    /// <summary>Tests: forget this page's import, so the next session imports the stored file again as a new visit would (with ShaderArtifactCache.Clear()).</summary>
    internal static void ResetImportForTest() { global::SpawnDev.ILGPU.PersistentShaderCache.ResetForTest(); lock (_warm) _warm.Clear(); LastPrecompiled = 0; LastWarmImportMs = LastWarmPrecompileMs = 0; }

    /// <summary>Tests: the files in ML's pre-12-09 store directory (0 once the legacy store is removed).</summary>
    internal static async Task<int> LegacyFileCountAsync()
    {
        if (!OperatingSystem.IsBrowser()) return 0;
        var legacy = new OpfsModelCache(SpawnDev.SpawnJS.SpawnJSRuntime.Instance!) { CacheDirectoryName = DirectoryName };
        return (await ((IModelStore)legacy).ListAsync().ConfigureAwait(false)).Count();
    }

    /// <summary>Deletes every stored shader file (ILGPU's store, and ML's pre-12-09 directory).</summary>
    public static async Task ClearAsync()
    {
        if (!OperatingSystem.IsBrowser()) return;
        await global::SpawnDev.ILGPU.PersistentShaderCache.ClearAsync().ConfigureAwait(false);
        await RemoveLegacyStoreAsync().ConfigureAwait(false);
    }
}
