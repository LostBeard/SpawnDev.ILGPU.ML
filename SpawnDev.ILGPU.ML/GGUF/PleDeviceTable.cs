using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.GGUF;

/// <summary>
/// The per-layer table of a model on the device, in the format of the file. The model runs without it, so it is memory to give back: whoever needs room gets it (<see cref="MemoryPressure"/>), behind all idle scratch and before a model
/// is dropped. While an answer uses it, it is only asked for, and the answer lets go of it between two tokens.
/// </summary>
internal sealed class PleDeviceTable : IDeviceMemoryReclaimer, IDisposable
{
    private readonly Accelerator _accelerator; private readonly MemoryBuffer1D<byte, Stride1D.Dense> _buffer; private readonly object _sync = new(); private readonly long _bytes;
    private int _users; private bool _gone;

    internal PleDeviceTable(Accelerator accelerator, MemoryBuffer1D<byte, Stride1D.Dense> buffer) { (_accelerator, _buffer, _bytes) = (accelerator, buffer, buffer.LengthInBytes); accelerator.RegisterReclaimer(this); }

    internal ArrayView1D<byte, Stride1D.Dense> View => _buffer.View;
    internal long Bytes => _gone ? 0 : _bytes;
    internal bool Gone => Volatile.Read(ref _gone);
    /// <summary>Somebody needed the memory while an answer used it.</summary>
    internal bool AskedFor { get; private set; }

    /// <summary>Keeps it from being given back until <see cref="Leave"/>. False: it is gone already.</summary>
    internal bool Enter() { lock (_sync) { if (_gone) return false; _users++; return true; } }
    internal void Leave() { lock (_sync) { _users--; if (_users == 0 && AskedFor) Free(); } }

    /// <summary>All of it, also while it is used: what is held by an answer is no more needed than what is not (<see cref="ModelResidency"/> measures other models by what does not count here).</summary>
    public long ReclaimableBytes => Bytes;
    /// <summary>The last to give back: scratch costs less to have again.</summary>
    public long LastUsedTimestamp => long.MaxValue;
    public long Reclaim(long bytesWanted) { lock (_sync) { if (_gone) return 0; if (_users > 0) { AskedFor = true; return 0; } Free(); return _bytes; } }

    public void Dispose() { lock (_sync) if (!_gone) Free(); }
    private void Free() { Volatile.Write(ref _gone, true); _accelerator.UnregisterReclaimer(this); _buffer.Dispose(); }      // (ILGPU keeps the memory until the work that is queued on it is done)
}
