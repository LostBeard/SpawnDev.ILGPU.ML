using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// CUDA: reads a few numbers from the device without holding up the host. The copy to page-locked memory is queued behind the work so far, and the task ends when it is done, whatever is queued after it. The usual reads wait for the
/// whole stream before they return, so the next step of a chat could only be launched when the card had nothing left to do.
/// <para>The thread that waits spins, as those reads do. An event that puts it to sleep (CU_EVENT_BLOCKING_SYNC) holds up the card as well: MEASURED 2026-12-30 (RTX 2060, a recorded step of Qwen3 4B, one step ahead, copies between the steps) 11.80 ms a token spinning,
/// 11.85 to 12.03 asleep.</para>
/// </summary>
internal sealed class QueuedRead<T> : IDisposable where T : unmanaged
{
    private readonly CudaAccelerator _acc; private readonly PageLockedArray1D<T> _lock; private readonly T[] _host; private IntPtr _done; private Task _last = Task.CompletedTask;

    /// <param name="most">Numbers a read can ask for.</param>
    public QueuedRead(CudaAccelerator accelerator, int most = 16)
    {
        _acc = accelerator; _lock = accelerator.AllocatePageLocked1D<T>(Math.Max(16, most)); _host = _lock.GetArray();
        using var binding = accelerator.BindScoped();
        CudaException.ThrowIfFailed(CudaAPI.CurrentAPI.CreateEvent(out _done, CudaEventFlags.CU_EVENT_DISABLE_TIMING));
    }

    /// <summary>The first value of <paramref name="from"/> as the work queued on the default stream so far leaves it. One read at a time.</summary>
    public Task<T> FirstAsync(ArrayView1D<T, Stride1D.Dense> from) => Queue(from.SubView(0, 1), () => _host[0]);

    /// <summary>All values of <paramref name="from"/>, as <see cref="FirstAsync"/>.</summary>
    public Task<T[]> AllAsync(ArrayView1D<T, Stride1D.Dense> from) { int n = (int)from.Length; return Queue(from, () => _host.AsSpan(0, n).ToArray()); }

    /// <summary>All values of <paramref name="from"/>, and the calling thread waits for them itself: for a caller that can do nothing before it has them, and for whom the change to another thread would be the larger part.</summary>
    public T[] All(ArrayView1D<T, Stride1D.Dense> from)
    {
        Send(from); using var binding = _acc.BindScoped(); CudaException.ThrowIfFailed(CudaAPI.CurrentAPI.SynchronizeEvent(_done)); return _host.AsSpan(0, (int)from.Length).ToArray();
    }

    private Task<R> Queue<R>(ArrayView1D<T, Stride1D.Dense> from, Func<R> result)
    {
        Send(from); var read = Task.Run(() => { using var binding = _acc.BindScoped(); CudaException.ThrowIfFailed(CudaAPI.CurrentAPI.SynchronizeEvent(_done)); return result(); }); _last = read; return read;
    }

    private void Send(ArrayView1D<T, Stride1D.Dense> from)
    {
        if (from.Length > _host.Length) throw new ArgumentOutOfRangeException(nameof(from), $"{from.Length} numbers, room for {_host.Length}");
        if (!_last.IsCompleted) throw new InvalidOperationException("the read before this one has not ended");
        using var binding = _acc.BindScoped();
        var stream = (CudaStream)_acc.DefaultStream; from.BaseView.CopyToCPUUnsafeAsync(stream, ref _host[0], from.Length);
        CudaException.ThrowIfFailed(CudaAPI.CurrentAPI.RecordEvent(_done, stream.StreamPtr));
    }

    public void Dispose()
    {
        try { _last.Wait(); } catch { }
        if (_done != IntPtr.Zero) using (_acc.BindScoped()) { CudaException.ThrowIfFailed(CudaAPI.CurrentAPI.SynchronizeEvent(_done)); CudaException.ThrowIfFailed(CudaAPI.CurrentAPI.DestroyEvent(_done)); _done = IntPtr.Zero; }
        _lock.Dispose();
    }
}
