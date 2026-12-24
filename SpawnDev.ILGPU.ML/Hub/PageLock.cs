using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>
/// A lock of the browser (<c>navigator.locks</c>) that all pages of the origin share, as they share its storage. It goes with the page that holds it, also when that page crashes. Where a browser has none, every call gets it.
/// </summary>
internal static class PageLock
{
    /// <summary>Takes the lock until the result is disposed, for this page alone or shared with others that ask for it shared; null, at once, when that is not possible now.</summary>
    public static async Task<IAsyncDisposable?> TryAsync(SpawnJSRuntime js, string name, bool shared = false)
    {
        using var locks = js.Get<LockManager?>("navigator.locks"); if (locks == null) return new Taken(null, null);
        var got = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously); var release = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var request = locks.Request(name, new LockRequestOptions { IfAvailable = true, Mode = shared ? "shared" : "exclusive" },
            (SpawnDev.SpawnJS.JSObjects.Lock? l) => { bool free = l != null; l?.Dispose(); got.TrySetResult(free); return free ? release.Task : Task.CompletedTask; });
        if (await Task.WhenAny(got.Task, request).ConfigureAwait(false) == request) await request.ConfigureAwait(false);      // an error of the request itself
        if (await got.Task.ConfigureAwait(false)) return new Taken(release, request);
        await request.ConfigureAwait(false); return null;
    }

    /// <summary>The same, tried again for up to two seconds: a page that closes something gives its lock back a moment later.</summary>
    public static async Task<IAsyncDisposable?> TryForAMomentAsync(Func<Task<IAsyncDisposable?>> attempt)
    {
        for (int n = 0; ; n++)
        {
            if (await attempt().ConfigureAwait(false) is { } taken) return taken;
            if (n == 40) return null;
            await Task.Delay(50).ConfigureAwait(false);
        }
    }

    private sealed class Taken(TaskCompletionSource? release, Task? request) : IAsyncDisposable
    {
        public async ValueTask DisposeAsync() { if (release != null && release.TrySetResult()) await request!.ConfigureAwait(false); }
    }
}
