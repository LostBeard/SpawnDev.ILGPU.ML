using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// CUDA: uploads from pageable host memory through a ring of page-locked slots. The driver does the same with a buffer of its own, but the caller waits for it until the stream is idle and most of the
/// bytes are over; here the caller copies into a slot and goes on, and the device reads that slot while the caller fills the next.
/// </summary>
/// <remarks>
/// MEASURED (Lore, tools/llm-bench/staged_upload_bench.cs, RTX 2060, i7-4770, 2.2 MB a piece; us a piece for 1 / 4 / 16 / 64 at once): page-locked 294 / 258 / 256 / 248, pageable 470 / 475 / 441 / 444,
/// this ring with 8 slots of a piece 467 / 373 / 346 / 343, the caller busy for 229 / 288 / 300 / 315 of them instead of 370 / 446 / 434 / 442. Copy threads of our own gained nothing, slots of 256 KB were slower.
/// </remarks>
internal sealed class UploadRing : IDisposable
{
    private readonly CudaAccelerator _acc;
    private readonly PageLockedArray1D<byte> _lock;
    private readonly byte[] _bytes;
    private readonly int _slotBytes;
    private readonly IntPtr[] _read;                  // slot i's event: the device has read what was put there last
    private int _next;

    public UploadRing(CudaAccelerator accelerator, int slotBytes, int slots)
    {
        _acc = accelerator; _slotBytes = slotBytes; _read = new IntPtr[slots];
        _lock = accelerator.AllocatePageLocked1D<byte>((long)slotBytes * slots, uninitialized: true);
        _bytes = _lock.GetArray();
        using var binding = accelerator.BindScoped();
        for (int i = 0; i < slots; i++) CudaException.ThrowIfFailed(CudaAPI.CurrentAPI.CreateEvent(out _read[i], CudaEventFlags.CU_EVENT_DISABLE_TIMING));
    }

    /// <summary>Page-locked bytes held.</summary>
    public long Bytes => _bytes.LongLength;

    /// <summary>Queues the copy of <paramref name="from"/> to <paramref name="to"/> on <paramref name="stream"/>. On return <paramref name="from"/> has been read. Waits only while the device has not yet read
    /// the slot that is next, which it was given a full round of the ring ago.</summary>
    public void Upload(CudaStream stream, ReadOnlySpan<byte> from, ArrayView<byte> to)
    {
        using var binding = _acc.BindScoped();
        for (int done = 0; done < from.Length;)
        {
            int slot = _next, n = Math.Min(_slotBytes, from.Length - done);
            _next = (slot + 1) % _read.Length;
            CudaException.ThrowIfFailed(CudaAPI.CurrentAPI.SynchronizeEvent(_read[slot]));      // an event that was never recorded is done
            from.Slice(done, n).CopyTo(_bytes.AsSpan(slot * _slotBytes, n));
            to.SubView(done, n).CopyFromCPUUnsafeAsync(stream, ref _bytes[slot * _slotBytes], n);
            CudaException.ThrowIfFailed(CudaAPI.CurrentAPI.RecordEvent(_read[slot], stream.StreamPtr));
            done += n;
        }
    }

    /// <summary>Waits until the device has read what was put into the ring.</summary>
    public void Dispose()
    {
        using (_acc.BindScoped())
            for (int i = 0; i < _read.Length; i++) if (_read[i] != IntPtr.Zero) { CudaException.ThrowIfFailed(CudaAPI.CurrentAPI.SynchronizeEvent(_read[i])); CudaException.ThrowIfFailed(CudaAPI.CurrentAPI.DestroyEvent(_read[i])); _read[i] = IntPtr.Zero; }
        _lock.Dispose();
    }
}
