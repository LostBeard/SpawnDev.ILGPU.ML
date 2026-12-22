using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Graph;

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

    /// <summary>The block <see cref="AddTensor"/> declared this tensor for; false when its experts are not here.</summary>
    public bool TryGetBlock(string tensorName, out int block)
    {
        block = _parts.TryGetValue(tensorName, out var part) ? part.Block : -1;
        return part != null;
    }

    internal MemoryBuffer? DeviceBuffer => _pool;

    /// <summary>
    /// Device memory an automatic load leaves free beside the weights and the expert pool: K/V cache, recurrent state and the scratch of a run. Not
    /// measured on a model of the size this is for yet; a caller that knows better passes the pool's size itself.
    /// </summary>
    internal const long WorkingBytes = 1536L << 20;

    /// <summary>
    /// A store with the quantized expert tensors of <paramref name="graph"/>'s MoE nodes declared (the n-th node is block n), or null when the experts stay
    /// in device memory whole. <paramref name="cacheBytes"/>: 0 = always whole; a size = always a pool of that size; null = a pool only when the device
    /// reports its free memory and the whole model with <see cref="WorkingBytes"/> does not fit in it. The loader fills the tensors, then calls
    /// <see cref="OpenFor"/>.
    /// </summary>
    public static ExpertStore? ForModel(Accelerator accelerator, ModelGraph graph, GGUFModel model, IReadOnlyDictionary<string, GGUFQuantizedWeight> quantized, long? cacheBytes)
    {
        if (cacheBytes == 0) return null;
        var nodes = graph.Nodes.Where(n => n.OpType == "MoE").ToArray();
        if (nodes.Length == 0) return null;
        var tensors = model.Tensors.ToDictionary(t => t.Name);
        long SizeOf(GGUFTensorInfo t) => GGMLTypes.TypeSize(t.Type, model.GetTensorElementCount(t));
        if (cacheBytes == null)
        {
            if (!accelerator.TryGetFreeMemory(out long free)) return null;
            long whole = graph.Initializers.Keys.Sum(n => tensors.TryGetValue(n, out var t) ? SizeOf(t) : 0);
            if (whole + WorkingBytes <= free) return null;
        }
        int Attr(GraphNode n, string key) => n.Attributes![key].GetInt32();
        int experts = Attr(nodes[0], "n_expert");
        var store = new ExpertStore(accelerator, nodes.Length, experts);
        for (int b = 0; b < nodes.Length; b++)
        {
            if (Attr(nodes[b], "n_expert") != experts) throw new NotSupportedException($"MoE block {b} has {Attr(nodes[b], "n_expert")} experts, block 0 has {experts}");
            store._atOnce = Math.Max(store._atOnce, Attr(nodes[b], "n_expert_used"));
            foreach (int input in ExpertInputs)
                if (quantized.ContainsKey(nodes[b].Inputs[input])) store.AddTensor(nodes[b].Inputs[input], b, SizeOf(tensors[nodes[b].Inputs[input]]) / experts);
        }
        return store._parts.Count > 0 ? store : null;
    }

    /// <summary>The MoE node inputs that hold one matrix an expert: gate, up and down.</summary>
    public static readonly int[] ExpertInputs = { 3, 5, 7 };
    private int _atOnce = 1;   // experts one token needs

    /// <summary>Opens a store made by <see cref="ForModel"/>, after everything else of the model is on the device: a pool of <paramref name="cacheBytes"/>, or
    /// (null) of what is free now less <see cref="WorkingBytes"/>.</summary>
    public void OpenFor(long? cacheBytes)
    {
        long bytes;
        if (cacheBytes is long given) bytes = given;
        else if (_acc.TryGetFreeMemory(out long free)) bytes = free - WorkingBytes;
        else throw new InvalidOperationException("the device no longer reports its free memory");
        Open(bytes, _atOnce);
        Console.WriteLine($"[ExpertStore] {Slots} of {Blocks * Experts} experts on the device ({DeviceBytes >> 20} MB, {SlotBytes} bytes a slot); all of them in {HostBytes >> 20} MB of host memory, {PageLockedBytes >> 20} MB page-locked");
    }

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

    /// <summary><see cref="FillAsync"/> from a tensor that is in memory already.</summary>
    public void Fill(string name, ReadOnlySpan<byte> bytes)
    {
        var part = _parts[name];
        if (bytes.Length != part.Bytes * Experts) throw new ArgumentException($"'{name}': {bytes.Length} bytes, expected {Experts} experts of {part.Bytes}", nameof(bytes));
        var h = _host[part.Block];
        if (h.Bytes.Length == 0) AllocateHost(h, part.Block);
        for (int e = 0; e < Experts; e++) bytes.Slice((int)(e * part.Bytes), (int)part.Bytes).CopyTo(h.Bytes.AsSpan((int)(e * h.ExpertBytes + part.Offset)));
        part.Filled = true;
    }

    // Windows lets the GPU lock about half of the RAM (NV1080: refused after 15.0 GB of 31.9). One refusal is the answer for the rest: every further try
    // allocates its array before CUDA refuses it, and that garbage comes on top of a load that fills the RAM.
    private bool _lockRefused;

    private void AllocateHost(HostBlock h, int block)
    {
        long bytes = h.ExpertBytes * Experts;
        if (bytes > Array.MaxLength) throw new NotSupportedException($"block {block}'s experts are {bytes} bytes; one block is one host array (at most {Array.MaxLength})");
        if (_acc.AcceleratorType == AcceleratorType.Cuda && !_lockRefused)
        {
            try
            {
                h.Lock = _acc.AllocatePageLocked1D<byte>(bytes, uninitialized: true);
                h.Bytes = h.Lock.GetArray();
                PageLockedBytes += bytes;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                _lockRefused = true;
                Console.WriteLine($"[ExpertStore] block {block}: {bytes >> 20} MB not page-locked after {PageLockedBytes >> 20} MB ({ex.Message}); this block and the ones filled after it upload from pageable memory");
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

    /// <summary>Expert <paramref name="expert"/>'s bytes of tensor <paramref name="tensorName"/> on the device, padded to whole 32-bit words (the kernels read words); throws when <see cref="EnsureResident"/> did not put it there.</summary>
    public ArrayView1D<byte, Stride1D.Dense> View(string tensorName, int expert)
        => Pool.SubView(OffsetOf(tensorName, expert), (_parts[tensorName].Bytes + 3) & ~3L);

    /// <summary>All slots: what a kernel binds that reads several experts, each at its <see cref="OffsetOf"/>.</summary>
    public ArrayView1D<byte, Stride1D.Dense> Pool => (_pool ?? throw new InvalidOperationException("the store is not open")).View;

    /// <summary>Where <see cref="View"/> begins in <see cref="Pool"/>, a multiple of 256; throws when the expert is not on the device.</summary>
    public long OffsetOf(string tensorName, int expert)
    {
        var part = _parts[tensorName];
        int slot = _policy?.SlotOf(part.Block, expert) ?? -1;
        if (slot < 0) throw new InvalidOperationException($"'{tensorName}': expert {expert} is not on the device (EnsureResident comes first)");
        return slot * SlotBytes + part.Offset;
    }

    /// <summary>The model goes through <paramref name="tokens"/> tokens (1 for a decode step): the clock of the eviction policy.</summary>
    public void NextToken(int tokens = 1) => _policy?.NextToken(tokens);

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
