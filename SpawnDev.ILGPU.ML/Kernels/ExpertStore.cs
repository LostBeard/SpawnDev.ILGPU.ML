using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The routed experts of a mixture-of-experts model that is larger than the card: every expert's weights stay in host memory, and a pool of equal
/// device SLOTS (one slot = one expert's gate + up + down) holds the ones in use, kept by <see cref="ExpertSlotPolicy"/>. A block's step calls
/// <see cref="EnsureResident"/> with the experts its router picked, then binds <see cref="View"/> for each. Design and measurements:
/// Plans/qwen4exp-expert-residency-2026-12-21.md.
/// </summary>
/// <remarks>
/// <para>Load: <see cref="AddTensor"/> for every expert tensor (its bytes are [expert][bytesPerExpert], as GGUF stores them), then
/// <see cref="FillAsync"/> for each, then <see cref="Open"/>. In host memory an expert's tensors are placed next to each other, so a miss is ONE upload.</para>
/// <para>Ordering: uploads go on the accelerator's default stream, the stream the operators launch on, so an upload into a slot runs after every kernel
/// already queued on it, and before every kernel queued after it. A slot can therefore be given away while the previous block's kernels still read it.
/// Kernels launched on another stream have no such guarantee.</para>
/// <para>Uploads do not wait: <c>CopyFromCPU</c> ends in a wait for the whole stream on desktop (46 misses a token would be 46 drains), so this uses the
/// unsynchronized copy. Its source must stay pinned and unchanged until the copy ran: the host blocks are pinned arrays that live as long as the store.</para>
/// </remarks>
internal sealed class ExpertStore : IDisposable, IDeviceSized
{
    private const int Align = 256;                    // WebGPU storage binding offsets; harmless elsewhere

    private sealed class Part
    {
        public required int Block;
        public required long Bytes;                   // of one expert
        public required long Offset;                  // in the expert's region (host and slot alike)
        public bool Filled;
    }

    private sealed class HostBlock
    {
        public long ExpertBytes;
        public byte[] Bytes = Array.Empty<byte>();
        public PageLockedArray1D<byte>? Lock;         // CUDA: the registration behind Bytes
    }

    private readonly Accelerator _acc;
    private readonly HostBlock[] _host;
    private readonly Dictionary<string, Part> _parts = new(StringComparer.Ordinal);
    private MemoryBuffer1D<byte, Stride1D.Dense>? _pool;
    private ExpertSlotPolicy? _policy;
    private int[] _slots = new int[8];
    private bool[] _missed = new bool[8];
    private bool _disposed;

    public int Blocks { get; }
    public int Experts { get; }
    /// <summary>Device bytes of one slot: the largest block's expert.</summary>
    public long SlotBytes { get; private set; }
    /// <summary>Experts the pool holds.</summary>
    public int Slots => _policy?.Slots ?? 0;
    public long DeviceBytes => _pool?.LengthInBytes ?? 0;
    /// <summary>Host bytes held, and how many of them are page-locked (CUDA; a refused registration leaves that block pageable: slower uploads, same result).</summary>
    public long HostBytes { get; private set; }
    public long PageLockedBytes { get; private set; }
    /// <summary>Experts found on the device / uploaded since <see cref="Open"/>, and the bytes uploaded.</summary>
    public long Hits => _policy?.Hits ?? 0;
    public long Misses => _policy?.Misses ?? 0;
    public long UploadedBytes { get; private set; }

    public ExpertStore(Accelerator accelerator, int blocks, int experts)
    {
        if (blocks <= 0 || experts <= 0) throw new ArgumentOutOfRangeException(nameof(blocks), $"blocks {blocks}, experts {experts}");
        _acc = accelerator; Blocks = blocks; Experts = experts;
        _host = new HostBlock[blocks];
        for (int i = 0; i < blocks; i++) _host[i] = new HostBlock();
    }

    /// <summary>True when this tensor's experts live here instead of in one resident device buffer.</summary>
    public bool Contains(string tensorName) => _parts.ContainsKey(tensorName);

    /// <summary>Declares one of <paramref name="block"/>'s expert tensors: <see cref="Experts"/> x <paramref name="bytesPerExpert"/> bytes, expert after expert.</summary>
    public void AddTensor(string name, int block, long bytesPerExpert)
    {
        if (_host[block].Bytes.Length > 0 || _pool != null) throw new InvalidOperationException($"'{name}': block {block} is already being filled");
        if (bytesPerExpert <= 0) throw new ArgumentOutOfRangeException(nameof(bytesPerExpert), $"'{name}': {bytesPerExpert} bytes an expert");
        var h = _host[block];
        _parts.Add(name, new Part { Block = block, Bytes = bytesPerExpert, Offset = h.ExpertBytes });
        h.ExpertBytes += (bytesPerExpert + Align - 1) / Align * Align;
    }

    /// <summary>Reads a declared tensor's bytes from <paramref name="source"/> (positioned at its first byte) into host memory.</summary>
    public async Task FillAsync(string name, Stream source, CancellationToken ct = default)
    {
        var part = _parts[name];
        var h = _host[part.Block];
        if (h.Bytes.Length == 0) AllocateHost(h, part.Block);
        for (int e = 0; e < Experts; e++)
            await source.ReadExactlyAsync(h.Bytes.AsMemory((int)(e * h.ExpertBytes + part.Offset), (int)part.Bytes), ct).ConfigureAwait(false);
        part.Filled = true;
    }

    private void AllocateHost(HostBlock h, int block)
    {
        long bytes = h.ExpertBytes * Experts;
        if (bytes > Array.MaxLength) throw new NotSupportedException($"block {block}'s experts are {bytes} bytes; one block is one host array (at most {Array.MaxLength})");
        if (_acc.AcceleratorType == AcceleratorType.Cuda)
        {
            try
            {
                h.Lock = _acc.AllocatePageLocked1D<byte>(bytes, uninitialized: true);
                h.Bytes = h.Lock.GetArray();
                PageLockedBytes += bytes;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Console.WriteLine($"[ExpertStore] block {block}: {bytes >> 20} MB not page-locked after {PageLockedBytes >> 20} MB ({ex.Message}); uploads from pageable memory");
            }
        }
        if (h.Bytes.Length == 0) h.Bytes = GC.AllocateUninitializedArray<byte>((int)bytes, pinned: true);
        HostBytes += bytes;
    }

    /// <summary>Allocates the device pool: as many slots as fit in <paramref name="deviceBytes"/> (never more than there are experts).</summary>
    /// <param name="minSlots">The most experts one step needs at once; fewer slots than this is an error here instead of in the middle of a run.</param>
    public void Open(long deviceBytes, int minSlots)
    {
        if (_pool != null) throw new InvalidOperationException("the store is already open");
        foreach (var (name, p) in _parts) if (!p.Filled) throw new InvalidOperationException($"'{name}' was declared but never filled");
        foreach (var h in _host) SlotBytes = Math.Max(SlotBytes, h.ExpertBytes);
        if (SlotBytes == 0) throw new InvalidOperationException("the store holds no tensors");
        long slots = Math.Min(deviceBytes / SlotBytes, (long)Blocks * Experts);
        if (slots < minSlots)
            throw new InvalidOperationException($"{deviceBytes >> 20} MB of device memory holds {slots} experts of {SlotBytes} bytes; a step needs {minSlots}");
        _pool = _acc.Allocate1D<byte>(slots * SlotBytes);
        _policy = new ExpertSlotPolicy(Blocks, Experts, (int)slots);
    }

    /// <summary>
    /// Puts the experts this step of <paramref name="block"/> runs (distinct ids) on the device: hits cost nothing, misses are queued as uploads. Their
    /// <see cref="View"/>s stay valid for kernels launched before the next call.
    /// </summary>
    public void EnsureResident(int block, ReadOnlySpan<int> experts)
    {
        var policy = _policy ?? throw new InvalidOperationException("the store is not open");
        ObjectDisposedException.ThrowIf(_disposed, this);
        int n = experts.Length;
        if (_slots.Length < n) { _slots = new int[n]; _missed = new bool[n]; }
        if (policy.Admit(block, experts, _slots, _missed) == 0) return;
        var h = _host[block];
        int done = 0;
        try
        {
            for (; done < n; done++)
            {
                if (!_missed[done]) continue;
                _pool!.View.SubView(_slots[done] * SlotBytes, h.ExpertBytes).BaseView.CopyFromCPUUnsafeAsync(ref h.Bytes[experts[done] * h.ExpertBytes], h.ExpertBytes);
                UploadedBytes += h.ExpertBytes;
            }
        }
        catch
        {
            // the policy already counts these as resident: a later step would read a slot nothing was written to
            for (int i = done; i < n; i++) if (_missed[i]) policy.Forget(block, experts[i]);
            throw;
        }
    }

    /// <summary>Expert <paramref name="expert"/>'s bytes of tensor <paramref name="tensorName"/> on the device; throws when <see cref="EnsureResident"/> did not put it there.</summary>
    public ArrayView1D<byte, Stride1D.Dense> View(string tensorName, int expert)
    {
        var part = _parts[tensorName];
        int slot = _policy?.SlotOf(part.Block, expert) ?? -1;
        if (slot < 0) throw new InvalidOperationException($"'{tensorName}': expert {expert} is not on the device (EnsureResident comes first)");
        return _pool!.View.SubView(slot * SlotBytes + part.Offset, part.Bytes);
    }

    /// <summary>One token decoded: the clock of the eviction policy.</summary>
    public void NextToken() => _policy?.NextToken();

    /// <summary>Frees the pool and the host copies. As for every device buffer: await the accelerator's queued work first.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        // desktop: a queued upload still reads the host blocks released below (the browser backends take the bytes when the copy is called)
        if (_acc.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.WebGL or AcceleratorType.Wasm)) _acc.Synchronize();
        _pool?.Dispose(); _pool = null;
        foreach (var h in _host) { h.Lock?.Dispose(); h.Lock = null; h.Bytes = Array.Empty<byte>(); }
    }
}
