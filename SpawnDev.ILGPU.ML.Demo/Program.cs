using Microsoft.AspNetCore.Components.Web;
using Microsoft.AspNetCore.Components.WebAssembly.Hosting;
using SpawnDev.AsyncFileSystem;
using SpawnDev.AsyncFileSystem.BrowserWASM;
using SpawnDev.SpawnJS;
using SpawnDev.ILGPU.ML.Demo;
using SpawnDev.ILGPU.ML.Demo.UnitTests;
using SpawnDev.UnitTesting;
using SpawnDev.WebTorrent;
using System.Reflection;

// Print build timestamp so we can verify we're running the right build via browser console
Console.WriteLine($"[SpawnDev.ILGPU.ML.Demo] Build: {BuildTimestamp.Value}");

var builder = WebAssemblyHostBuilder.CreateDefault(args);
builder.Services.AddSpawnJSRuntime(out var JS);
JS.Verbose = false;

// allow firing the gc collection from JS (for debugging purposes)
JS.Set("_gcCollect", () => GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: true));

// Cross-platform persistent file system (OPFS in browser, native on desktop)
builder.Services.AddSingleton<IAsyncFS, AsyncFSFileSystemDirectoryHandle>();

// WebTorrent client for P2P model delivery. Persist torrents + pieces to OPFS (the IAsyncFS singleton =
// navigator.getDirectory()) so a downloaded model SURVIVES page reloads — the client restores its torrents
// on startup instead of re-downloading — and so the /cache page can list/cancel/remove/seed them. The
// AsyncFS exposes JS-typed writes (TypedArray/Blob/ArrayBuffer) so piece bytes stay JS-side (no .NET byte[]
// hop), and the loader streams them straight to the GPU via CopyFromStreamAsync's zero-copy IJSReadStream.
builder.Services.AddSingleton<WebTorrentClient>(sp =>
{
    var client = new WebTorrentClient(new WebTorrentClientOptions { AsyncFileSystem = sp.GetRequiredService<IAsyncFS>() });
    // Restore persisted torrents from OPFS so a page reload REUSES the downloaded pieces instead of
    // re-downloading (the ML demo never did this — unlike the WebTorrent demo — so every refresh re-pulled
    // the model). Fire-and-forget; runs when the client is first resolved (after the OPFS FS has started).
    _ = client.RestoreFromStorageAsync();
    return client;
});

// Model delivery: plain HTTP from the models host (models.spawndev.com, Hugging Face as the fallback), cached in OPFS. No WebTorrent.
// One instance so every demo AND the cache-management page see the same cached models.
// ⚠️ MUST be a singleton, and demos must INJECT it rather than newing their own. Two reasons:
//   1. The cache page reports downloads in flight (HubModelSource.ActiveDownloads). A per-page source only
//      knows about its own, which is precisely the wrong answer for a cache UI.
//   2. The per-key gate that stops two callers racing the same download lives on the shared downloader.
//      Separate instances would both download the same model into the same OPFS entry.
// The HttpClient is only used by OpenForInspectionAsync (ranged, non-caching); everything else uses fetch
// so the payload stays JS-side.
builder.Services.AddSingleton(sp => new SpawnDev.ILGPU.ML.Hub.HubModelSource(
    sp.GetRequiredService<SpawnJSRuntime>(), sp.GetRequiredService<HttpClient>()));

// Register test types as singletons for UnitTestsView discovery
// DumpFolder test runs FIRST — verifies results can be written
builder.Services.AddSingleton<DumpFolderTests>();
// HuggingFace CDN tests run next — no GPU needed, validates API + downloads
builder.Services.AddSingleton<HuggingFaceTests>();
// Model Inspector tests — pure CPU parsing, no GPU. Registered standalone so they run ONCE in the
// browser runtime, not once per backend lane (inspection never touches an accelerator).
builder.Services.AddSingleton<ModelInspectorTests>();
builder.Services.AddSingleton<WebGPUTests>();
builder.Services.AddSingleton<WasmTests>();
builder.Services.AddSingleton<WebGLTests>();
builder.Services.AddSingleton<DefaultTests>();

builder.Services.AddSingleton(sp => new HttpClient { BaseAddress = new Uri(builder.HostEnvironment.BaseAddress) });
builder.Services.AddSingleton<SpawnDev.ILGPU.Services.ShaderDebugService>();

// Every WGSL kernel generated in this page whose shared array SpawnDev.ILGPU scalar-backs (5.4.76+: a "// scalar-backed (WGSL 8.5.1.3 ...): a scalar store
// in M" comment on the declaration) prints "[ScalarBacked] <kernel>: <declaration + reason>". Lanes of one shared vec4 written by different invocations
// race in WGSL; ILGPU answers with scalar backing, which costs the 16-byte LDS reads (an RTX 4070: D40 attention +19%, linear +15%), so an ML kernel listed
// here should store whole F4s instead (tools/gen_linear_large.py, 12-15). Precompiled kernels loaded from the embedded bundle are not generated here: grep
// the bundle for them. PMT_CONSOLE_LOG=ScalarBacked keeps the lines in the test log. The hook chains whatever was set before it.
{
    var prevShaderHook = SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackend.OnShaderCompiled;
    SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackend.OnShaderCompiled = (name, wgsl, entry) =>
    {
        prevShaderHook?.Invoke(name, wgsl, entry);
        if (wgsl == null || !wgsl.Contains("scalar-backed")) return;
        foreach (var line in wgsl.Split('\n'))
            if (line.Contains("scalar-backed")) Console.WriteLine($"[ScalarBacked] {name}: {line.Trim()}");
    };
}

builder.RootComponents.Add<App>("#app");
builder.RootComponents.Add<HeadOutlet>("head::after");

await builder.Build().SpawnJSRunAsync();
