using System.Runtime.CompilerServices;
using global::ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Hub;

/// <summary>
/// Weights on their way to the device. In WebKit <c>queue.writeBuffer</c> copies its bytes into new shared memory and returns; its GPU process keeps each copy until the queue has taken it, and nothing slows a page down that writes faster than that
/// (WebKit's RemoteQueueProxy.cpp and Queue.mm, read by Data, 2026-12-31). A phone gives a page little more than a small model needs, so an upload there waits for the queue every <see cref="Most"/> bytes.
/// FOUND by Worf on 2026-12-31: Qwen3 0.6B Q8_0 with 4,096 tokens (1,097 MB of buffers) lost the device on an iPhone 17 (Safari 26.5) at the end of its first load in 5 of 7 sessions, since a load had no slow small reads between its uploads any more.
/// </summary>
internal static class UploadRoom
{
    /// <summary>The most bytes on their way; 0: never waits. Env GGUF_UPLOAD_ROOM_MB.</summary>
    internal static long Most = int.TryParse(Environment.GetEnvironmentVariable("GGUF_UPLOAD_ROOM_MB"), out int mb) ? (long)mb << 20 : 64L << 20;
    /// <summary>Tests: how often an upload has waited.</summary>
    internal static int Waits;
    private sealed class Way { public long Bytes; }
    private static readonly ConditionalWeakTable<Accelerator, Way> Ways = new();

    /// <summary>After <paramref name="bytes"/> were written to <paramref name="accelerator"/>. Throws when the device is gone.</summary>
    internal static async Task WroteAsync(Accelerator accelerator, long bytes)
    {
        if (Most <= 0 || !DeviceRoom.InWebKit) return;
        var way = Ways.GetOrCreateValue(accelerator); if (Interlocked.Add(ref way.Bytes, bytes) < Most) return;
        await DrainAsync(accelerator).ConfigureAwait(false);
    }

    /// <summary>Waits, in WebKit, until everything written so far has arrived.</summary>
    internal static async Task DrainAsync(Accelerator accelerator)
    {
        if (Most <= 0 || !DeviceRoom.InWebKit) return;
        Interlocked.Exchange(ref Ways.GetOrCreateValue(accelerator).Bytes, 0); Interlocked.Increment(ref Waits);
        await accelerator.SynchronizeAsync().ConfigureAwait(false);
    }
}
