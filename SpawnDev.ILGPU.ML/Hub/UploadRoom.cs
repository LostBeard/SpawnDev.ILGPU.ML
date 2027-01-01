using System.Runtime.CompilerServices;
using global::ILGPU;
using global::ILGPU.Runtime;
using SpawnDev.SpawnJS.Toolbox;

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
    /// <summary>A stream's bytes go to the device in pieces of this size, with a look at the room after each (a multiple of 4; tests make it small).</summary>
    internal static int Piece = Tensors.BufferPool.StreamPiece;
    /// <summary>Tests: how often an upload has waited, and the most bytes that were on their way at a time.</summary>
    internal static int Waits; internal static long Highest;
    /// <summary>Tests: how many arrays were given back.</summary>
    internal static int Freed;
    private sealed class Way { public long Bytes; }
    private static readonly ConditionalWeakTable<Accelerator, Way> Ways = new();

    /// <summary>
    /// The next <paramref name="bytes"/> of <paramref name="from"/> into the start of <paramref name="to"/>. In WebKit it looks at the room after every piece: one look behind a whole matrix let the 183 MB of an output matrix go at once (Qwen2.5 1.5B,
    /// 2027-01-01: loads of it froze on iPhones in the middle of the weights).
    /// <para>A page without shared memory (GitHub Pages) gets every piece of a file as a new array: 1 GB of them in 2.6 s on an iPhone 17 Pro, which wait for the browser's garbage collection while the weights fill the memory beside them. Detaching an array
    /// gives its memory back at once (WebKit's arrayBufferCopyAndDetach and ArrayBuffer::transferTo), and writeBuffer has copied it when it returns.</para>
    /// </summary>
    internal static async Task CopyAsync(Accelerator accelerator, ArrayView1D<byte, Stride1D.Dense> to, Stream from, long bytes, CancellationToken ct)
    {
        bool looks = Most > 0 && DeviceRoom.InWebKit;
        for (long done = 0; done < bytes;)
        {
            long n = looks ? Math.Min(Piece, bytes - done) : bytes;
            var place = (IContiguousArrayView)to.SubView(done, n).BaseView;
            if (looks && GivesItsOwn(from) && place.Buffer is IBrowserMemoryBuffer device && ((place.IndexInBytes | n) & 3) == 0)
            {
                using var piece = await ((IJSReadStream)from).ReadUint8ArrayAsync((int)n, ct).ConfigureAwait(false);
                if (piece.Length != n) throw new EndOfStreamException($"{piece.Length} of {n} bytes");
                device.CopyFromJS(piece, place.IndexInBytes);
                using var memory = piece.Buffer; memory.Transfer(0).Dispose(); Interlocked.Increment(ref Freed);
            }
            else await to.SubView(done, n).CopyFromStreamAsync(from, Tensors.BufferPool.StreamPiece, ct).ConfigureAwait(false);
            await WroteAsync(accelerator, n).ConfigureAwait(false); done += n;
        }
    }

    /// <summary>The next bytes of <paramref name="from"/> into all of <paramref name="to"/>, in WebKit piece by piece as above.</summary>
    internal static Task CopyAsync<T>(Accelerator accelerator, ArrayView1D<T, Stride1D.Dense> to, Stream from, CancellationToken ct) where T : unmanaged
        => Most > 0 && DeviceRoom.InWebKit ? CopyAsync(accelerator, to.BaseView.Cast<byte>().AsDense(), from, to.LengthInBytes, ct) : to.CopyFromStreamAsync(from, Tensors.BufferPool.StreamPiece, ct);

    /// <summary>In WebKit, a line before each step of a load: a phone that runs out of memory freezes without a word, and the last line says where.</summary>
    internal static void Say(Accelerator accelerator, string step)
    {
        if (DeviceRoom.InWebKit) Console.WriteLine($"[Load] {step}; {accelerator.AllocatedDeviceBytes >> 20} MB on the device");
    }

    // Streams that make a new array for every read and keep nothing of it. Not those that give out views of a window or of memory they use again.
    private static bool GivesItsOwn(Stream stream) => stream is BlobStream || stream is GGUF.GGUFSplitStream { Parts: var parts } and IJSReadStream && parts.All(p => p is BlobStream);

    /// <summary>After <paramref name="bytes"/> were written to <paramref name="accelerator"/>. Throws when the device is gone.</summary>
    internal static async Task WroteAsync(Accelerator accelerator, long bytes)
    {
        if (Most <= 0 || !DeviceRoom.InWebKit) return;
        var way = Ways.GetOrCreateValue(accelerator); long all = Interlocked.Add(ref way.Bytes, bytes); Highest = Math.Max(Highest, all); if (all < Most) return;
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
