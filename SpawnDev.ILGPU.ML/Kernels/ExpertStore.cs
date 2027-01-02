using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The routed experts of a mixture-of-experts model that is larger than the card: every expert's weights stay in host memory, and a pool of device
/// SLOTS (one slot = one expert's gate + up + down) holds the ones in use, kept by <see cref="ExpertSlotPolicy"/>. The pool has PARTS, each a device buffer
/// with slots of one size for blocks of its own (<see cref="Divide"/>): a block's step reads one buffer. A block's step calls
/// <see cref="EnsureResident"/> with the experts its router picked, then binds <see cref="View"/> for each. Design and measurements:
/// Plans/qwen4exp-expert-residency-2026-12-21.md.
/// </summary>
/// <remarks>
/// <para>Load: <see cref="AddTensor"/> for every expert tensor (its bytes are [expert][bytesPerExpert], as GGUF stores them), then
/// <see cref="FillAsync"/> for each, then <see cref="Open"/>. In host memory an expert's tensors are placed next to each other, so a miss is ONE upload.</para>
/// <para>Ordering: uploads go on the accelerator's default stream, the stream the operators launch on, so an upload into a slot runs after every kernel
/// already queued on it, and before every kernel queued after it. A slot can therefore be given away while the previous block's kernels still read it.
/// Kernels launched on another stream have no such guarantee. On CUDA a decode step's misses go on a second stream instead, ordered by events:
/// <see cref="TryAdmitBeside"/>.</para>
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
        public GGUFTensorInfo? InFile;                // the bytes stay there (LeaveInFile)
    }

    private sealed class HostBlock
    {
        public required int Block;
        public long ExpertBytes;
        public long LastOffset;                       // of the tensor declared last
        public byte[] Bytes = Array.Empty<byte>();
        public PageLockedArray1D<byte>? Lock;         // CUDA: the registration behind Bytes
    }

    private readonly Accelerator _acc;
    private readonly HostBlock[] _host;
    private readonly Dictionary<string, Part> _parts = new(StringComparer.Ordinal);
    /// <summary>A part of the pool: the blocks that use it, the bytes of its slots and how many it has.</summary>
    internal sealed record PoolPart(int[] Blocks, long SlotBytes, int Slots);
    private PoolPart[] _poolParts = Array.Empty<PoolPart>();
    private int[] _partOf = Array.Empty<int>(), _firstSlot = Array.Empty<int>();       // block -> part, part -> the first of its slots in the policy's numbering
    private MemoryBuffer1D<byte, Stride1D.Dense>[]? _pool;                             // by part
    private ExpertSlotPolicy? _policy;
    private int[] _slots = new int[8];
    private bool[] _missed = new bool[8];
    private bool _disposed;

    public int Blocks { get; }
    public int Experts { get; }
    /// <summary>Device bytes of the largest slot: the largest block's expert.</summary>
    public long SlotBytes { get; private set; }
    /// <summary>Experts the pool holds.</summary>
    public int Slots => _policy?.Slots ?? 0;
    /// <summary>Experts the pool holds at once for this block: the slots of its part.</summary>
    public int SlotsFor(int block) => _policy?.SlotsFor(block) ?? 0;
    public long DeviceBytes => _pool == null ? 0 : _poolParts.Sum(p => p.Slots * p.SlotBytes);
    /// <summary>The pool's parts; empty before <see cref="Open"/>.</summary>
    internal IReadOnlyList<PoolPart> PoolParts => _poolParts;
    /// <summary>Host bytes held, and how many of them are page-locked (CUDA; a refused registration leaves that block pageable: slower uploads, same result).</summary>
    public long HostBytes { get; private set; }
    public long PageLockedBytes { get; private set; }
    /// <summary>Experts found on the device / uploaded since <see cref="Open"/>, and the bytes uploaded.</summary>
    public long Hits => _policy?.Hits ?? 0;
    public long Misses => _policy?.Misses ?? 0;
    /// <summary><see cref="Misses"/> by block, a copy.</summary>
    public long[] MissesByBlock() => (long[]?)_policy?.MissesOf.Clone() ?? new long[Blocks];
    /// <summary>How often a full pool was searched for the experts that leave, and the milliseconds that took.</summary>
    public (int Count, double Ms) Searches => _policy is { } p ? (p.Searches, p.SearchMs) : default;
    public long UploadedBytes { get; private set; }

    private readonly double _halfLife;

    /// <param name="halfLifeTokens">See <see cref="ExpertSlotPolicy"/>; tests of a few tokens pass a short one.</param>
    public ExpertStore(Accelerator accelerator, int blocks, int experts, double halfLifeTokens = 32)
    {
        _halfLife = halfLifeTokens;
        if (blocks <= 0 || experts <= 0) throw new ArgumentOutOfRangeException(nameof(blocks), $"blocks {blocks}, experts {experts}");
        _acc = accelerator; Blocks = blocks; Experts = experts;
        _host = new HostBlock[blocks];
        for (int i = 0; i < blocks; i++) _host[i] = new HostBlock { Block = i };
    }

    /// <summary>True when this tensor's experts live here instead of in one resident device buffer.</summary>
    public bool Contains(string tensorName) => _parts.ContainsKey(tensorName);

    /// <summary>The block <see cref="AddTensor"/> declared this tensor for; false when its experts are not here.</summary>
    public bool TryGetBlock(string tensorName, out int block)
    {
        block = _parts.TryGetValue(tensorName, out var part) ? part.Block : -1;
        return part != null;
    }

    internal IReadOnlyList<MemoryBuffer> DeviceBuffers => _pool ?? Array.Empty<MemoryBuffer1D<byte, Stride1D.Dense>>();

    /// <summary>Tokens of a prompt that run in one piece on a mixture-of-experts model (<see cref="InferenceSession.PromptChunk"/>). What a run needs grows with its rows, 0.37 MB each in Qwen4
    /// (measured, 16 to 8,192 rows, a straight line): a prompt of 8,192 tokens in one piece took 3 GB that experts could have had. In parts of this size it is as fast.</summary>
    internal static readonly int PromptChunk = int.TryParse(Environment.GetEnvironmentVariable("GGUF_MOE_PROMPT_PART"), out int part) && part >= 256 ? part : 1024;      // the switch is for measurements

    /// <summary>
    /// Device memory an automatic load leaves free beside the weights and the expert pool, for contexts of up to <paramref name="contextTokens"/>: the K/V store in <paramref name="kv"/>, the state of the
    /// recurrent and sparse-attention blocks with the copies a later prompt goes on from (<see cref="InferenceSession.KeptStates"/>), the scratch of a run of <see cref="PromptChunk"/> rows, and a rest of 1/16 of the device (at most 1 GB). The rest matters: Windows starts to move
    /// buffers out and in while a card still reports free memory. RTX 2060, 12 GB, Qwen4-35B: 42-45 ms a token with 513 MB reported free, 161 with 421; it began near 490 MB, and it comes from one token to
    /// the next. 360 MB less for experts cost nothing measurable (43.4 ms a token against 44.6).
    /// <para>WebGPU does not name the device's size (MemorySize is its largest buffer): 1/16 of the budget, which <see cref="DeviceRoom"/> measured. And nothing for a prompt: decoding never touches that memory, and the browser moves out
    /// what was not used for longest. RTX 2060, Chrome, a prompt of 17,000 characters: 59.1 s with a pool of 7,500 MB, 58.0 with 6,500, and behind it 111 ms a token against 130 (Lore, 2026-12-23, one run each).
    /// Not so in WebKit, which moves nothing out and ends the page (<see cref="DeviceRoom.WebKitMost"/>): there a prompt's memory stays free too.</para>
    /// </summary>
    internal static long ReserveBytes(Accelerator accelerator, ModelGraph graph, GGUFModel model, int contextTokens, KVCachePrecision kv, out long kvBytes)
    {
        long work = WorkBytes(graph, model, contextTokens, kv, out kvBytes, out long prompt), there = accelerator.AcceleratorType == AcceleratorType.WebGPU ? accelerator.DeviceMemoryBudgetBytes ?? WholeBytes(graph, model) : 0;
        return there > 0 ? Math.Min(there / 16, 1L << 30) + work - (DeviceRoom.InWebKit ? 0 : prompt) : Spare(accelerator) + work;
    }

    /// <summary>What a pool leaves free beside what the model takes, where the device reports its free memory.</summary>
    internal static long Spare(Accelerator accelerator) => Math.Min(accelerator.MemorySize / 16, 1L << 30);

    /// <summary><see cref="ReserveBytes"/> without the rest: what the model itself takes beside its weights. Known from its header alone (<see cref="ModelNeeds"/>). <paramref name="promptBytes"/>: the part of it that only a prompt uses.</summary>
    internal static long WorkBytes(ModelGraph graph, GGUFModel model, int contextTokens, KVCachePrecision kv, out long kvBytes, out long promptBytes)
    {
        kvBytes = 0;
        long bytes = 64L << 20;          // what a run of one token takes
        if (graph.Outputs.Any(o => o.Name == GGUFGraphBuilder.Pooled))          // a vector of a text: nothing is kept, and the whole text runs at once
        {
            promptBytes = 48 * 4 * model.EmbeddingLength * Math.Min(contextTokens, model.ContextLength); return bytes + promptBytes;
        }
        var (heads, dims) = GGUFGraphBuilder.GetKvCacheGeometry(model); if (kv == KVCachePrecision.Q8 && (!GGUFDecodeKVCache.EightBitsFit(heads, dims) || GgufKindRules.ChangesScores(model))) kv = KVCachePrecision.F16;
        long widest = 0;
        for (int l = 0; l < heads.Length; l++)
        {
            long row = GGUFDecodeKVCache.BytesOf(kv, (long)heads[l] * dims[l]);      // a token's keys, and as many bytes of its values
            kvBytes += (GGUFGraphBuilder.ValuesAreKeys(model) ? 1 : 2) * row * contextTokens; widest = Math.Max(widest, row * contextTokens);
            var (ratio, _) = GGUFGraphBuilder.SparseBlocks(model, l);
            if (ratio > 0) bytes += 4 * SparseAttentionKernels.StoreLength(Math.Max(1, contextTokens / ratio), (int)model.GetMetadataInt($"{model.Architecture}.attention.indexer.key_length"));
        }
        if (kv != KVCachePrecision.F32 && GGUFDecodeKVCache.StagesSixteenBits) kvBytes += widest;      // the store's conversion scratch
        bytes += kvBytes;
        foreach (var n in graph.Nodes.Where(n => n.OpType == "GatedDeltaNet"))
        {
            long A(string key) => n.Attributes![key].GetInt64();
            long v = A("num_v_heads") * A("head_v_dim"), k = A("num_k_heads") * A("head_k_dim"), steps = n.Attributes!.TryGetValue("steps", out var often) ? often.GetInt64() : 1;
            long scan = v * A("head_k_dim"), history = 3 * ((1 + steps) * k + steps * v);     // a history of three rows, which has a staging copy
            bytes += 4 * (scan + 2 * history) + (InferenceSession.KeptStates + 1) * 4 * (scan + history);      // and the copies: those a later prompt goes on from, and the one a cancelled part of a prompt goes back to
        }
        foreach (var n in graph.Nodes.Where(n => n.OpType == "Mamba2"))             // the state and the convolution's last rows, with the same copies
        {
            int A(string key) => (int)n.Attributes![key].GetInt64(); var s = new Mamba2Sizes(A("inner"), A("heads"), A("groups"), A("states"), graph.Initializers[n.Inputs[1]][^1]); long state = (long)s.Inner * s.States, rows = (long)s.Before * s.Row;
            bytes += 4 * (state + 2 * rows) + (InferenceSession.KeptStates + 1) * 4 * (state + rows);
        }
        foreach (var n in graph.Nodes.Where(n => n.OpType == "CausalTaps"))         // rows by position, their staging copy, and the copies as above
            bytes += 4L * (2 + InferenceSession.KeptStates + 1) * InklingKernels.RingRows((int)n.Attributes!["taps"].GetInt64()) * graph.Initializers[n.Inputs[1]][^1];
        promptBytes = PromptBytes(model, contextTokens, PromptChunk, PartsTogether);
        return bytes + promptBytes;
    }

    /// <summary>What a prompt takes on the device while it is read, in parts of <paramref name="part"/> tokens of which <paramref name="together"/> pass the blocks together.</summary>
    internal static long PromptBytes(GGUFModel model, int contextTokens, int part, int together)
    {
        // the parts that wait between two blocks (PartsTogether): their residuals, and up to Qwen4's PLE block the n-gram embeddings
        long waiting = 4 * model.EmbeddingLength * (model.GetMetadataInt($"{model.Architecture}.hyper_connection.count", 1) + 1) * Math.Max(0, Math.Min(contextTokens, (long)together * part) - part);
        return waiting + 48 * 4 * model.EmbeddingLength * Math.Min(contextTokens, part);   // 0.37 MB a row at 2,048 values: 48 rows of the model's width
    }

    /// <summary>Tokens a part has while a long prompt is read with memory the pool lends (<see cref="Pipelines.GgufGenerator"/>, BorrowForPromptAsync); 0: never (env GGUF_MOE_LONG_PART). Qwen4 Q4 on an RTX 2060 reads 32,637 tokens in 49.7 s so, in parts of 1,024 in 56.1 s (GGUFGROWS),
    /// see Plans/growing-memory-2027-01-01.md.</summary>
    internal static int LongPart = int.TryParse(Environment.GetEnvironmentVariable("GGUF_MOE_LONG_PART"), out int longPart) ? longPart : 8192;

    /// <summary>Every expert is on the device: nothing is brought for a prompt.</summary>
    internal bool HoldsAll => _poolParts.All(p => p.Slots >= p.Blocks.Length * Experts);

    internal static long WholeBytes(ModelGraph graph, GGUFModel model)
    {
        var tensors = model.Tensors.ToDictionary(t => t.Name);
        return graph.Initializers.Keys.Sum(n => tensors.TryGetValue(n, out var t) ? DeviceSize(model, t) : 0);
    }

    // experts in 16-bit float are held as fp32: only matrices of two dimensions have kernels for 16 bits
    private static long DeviceSize(GGUFModel model, GGUFTensorInfo t) => GGMLTypes.TypeSize(t.Type is GGMLType.F16 or GGMLType.BF16 && t.Dimensions.Length == 3 ? GGMLType.F32 : t.Type, model.GetTensorElementCount(t));

    /// <summary>Whether a pool can hold experts of this type: the block-quantized ones. Those in fp32 or 16-bit float are always on the device whole.</summary>
    internal static bool CanHold(GGMLType type) => type is not (GGMLType.F32 or GGMLType.F16 or GGMLType.BF16);

    /// <summary>What <see cref="ForModel"/> wants to be free before it keeps every expert on the device; 0 for a model without experts, whose weights have nowhere else to go. For <see cref="DeviceRoom.LimitAsync"/> before it.</summary>
    internal static long NeedOf(Accelerator accelerator, ModelGraph graph, GGUFModel model, int contextTokens, KVCachePrecision kv, long besides) =>
        !graph.Nodes.Any(n => n.OpType == "MoE") ? 0 : WholeBytes(graph, model) + ReserveBytes(accelerator, graph, model, contextTokens, kv, out _) + besides;

    /// <summary>
    /// A store with the quantized expert tensors of <paramref name="graph"/>'s MoE nodes declared (the n-th node is block n, and one with the experts of an earlier node is that block again), or null when the experts stay
    /// in device memory whole. <paramref name="cacheBytes"/>: 0 = always whole; a size = always a pool of that size; null = a pool only when the device
    /// reports its free memory and the whole model with <see cref="ReserveBytes"/> for <paramref name="contextTokens"/> does not fit in it. <paramref name="besides"/>: more to keep free, for what else runs with the model. The loader fills the tensors, then calls
    /// <see cref="OpenFor"/>.
    /// </summary>
    public static ExpertStore? ForModel(Accelerator accelerator, ModelGraph graph, GGUFModel model, IReadOnlyDictionary<string, GGUFQuantizedWeight> quantized, long? cacheBytes, int contextTokens = 4096, KVCachePrecision kv = KVCachePrecision.F16, long besides = 0, long besidesLater = 0)
    {
        if (cacheBytes == 0) return null;
        var nodes = graph.Nodes.Where(n => n.OpType == "MoE").DistinctBy(n => n.Inputs[ExpertInputs[0]]).ToArray();         // a looped block (Inkling-2-Mini) has a node for every pass
        if (nodes.Length == 0) return null;
        var tensors = model.Tensors.ToDictionary(t => t.Name);
        long SizeOf(GGUFTensorInfo t) => GGMLTypes.TypeSize(t.Type, model.GetTensorElementCount(t));
        long reserve = ReserveBytes(accelerator, graph, model, contextTokens, kv, out long kvBytes) + besides;
        if (cacheBytes == null)
        {
            if (!accelerator.TryGetFreeMemory(out long free)) return null;
            if (WholeBytes(graph, model) + reserve <= free) return null;
        }
        long later = model.StoreGrows && cacheBytes == null && contextTokens > FirstTokens && InPlace && GGUFDecodeKVCache.CanGrow(accelerator) ? kvBytes - (long)((double)kvBytes / contextTokens * FirstTokens) : 0;
        int Attr(GraphNode n, string key) => n.Attributes![key].GetInt32();
        int experts = Attr(nodes[0], "n_expert");
        var store = new ExpertStore(accelerator, nodes.Length, experts) { Reserve = reserve, KvReserve = cacheBytes == null ? kvBytes : long.MaxValue, _later = later, _besidesLater = later > 0 ? besidesLater : 0, Popularity = ExpertPopularity.Of(model.Name, nodes.Length, experts) };
        for (int b = 0; b < nodes.Length; b++)
        {
            if (Attr(nodes[b], "n_expert") != experts) throw new NotSupportedException($"MoE block {b} has {Attr(nodes[b], "n_expert")} experts, block 0 has {experts}");
            store._atOnce = Math.Max(store._atOnce, Attr(nodes[b], "n_expert_used"));
            foreach (string name in TensorsOf(nodes[b].Inputs))
                if (quantized.ContainsKey(name)) store.AddTensor(name, b, SizeOf(tensors[name]) / experts);
        }
        if (store._parts.Count == 0) return null;
        store.StaysInFile = ChooseFile(model, store._host.Sum(h => h.ExpertBytes * experts));
        return store;
    }

    /// <summary>The MoE node inputs that hold one matrix an expert: gate, up and down.</summary>
    public static readonly int[] ExpertInputs = { 3, 5, 7 };
    /// <summary>The tensors with a MoE node's experts, each once. A file may have an expert's gate and up matrix behind one another in one tensor (<c>ffn_gate_up_exps</c>); the node then names it for both.</summary>
    internal static IEnumerable<string> TensorsOf(IReadOnlyList<string> inputs) => ExpertInputs.Select(i => inputs[i]).Distinct();
    private int _atOnce = 1;   // experts one token needs

    /// <summary>What <see cref="OpenFor"/> leaves free when it chooses the pool's size (<see cref="ReserveBytes"/>).</summary>
    internal long Reserve { get; private set; }

    /// <summary>The part of it that is for the K/V store; <see cref="long.MaxValue"/> when the caller chose the pool's size, and with it what is left.</summary>
    internal long KvReserve { get; private set; } = long.MaxValue;

    /// <summary>The rows a K/V store that grows has memory for at the beginning.</summary>
    internal const int FirstTokens = 4096;
    private long _later, _besidesLater;       // what the K/V store, and that of a draft block, take when the chat has become as long as it may, beyond the first rows
    /// <summary>The pool has the memory of the chat's later tokens until they come (<see cref="LendAsync"/>): the K/V stores beside it begin with <see cref="FirstTokens"/> rows.</summary>
    internal bool LendsToChat { get; private set; }
    private long _free;                       // of what is the chat's: free on the device, in nobody's hands

    /// <summary>
    /// The chat's K/V rows take <paramref name="bytes"/> more from now on: the pool gives as much, unless it is free already. What the model takes on the device stays what it was behind the load, so nobody has to ask how much is free.
    /// Between two tokens, and before the first part of a prompt. The load has made sure that the smallest pool and the longest chat fit together; a vision tower that came later may have taken that room: then this throws, and nothing has changed for the chat.
    /// </summary>
    internal async Task LendAsync(long bytes, CancellationToken ct = default)
    {
        if (!LendsToChat || bytes <= 0) return;
        if (bytes > _free) _free += await GiveAsync(bytes - _free, ct).ConfigureAwait(false);
        if (bytes > _free && (!_acc.TryGetFreeMemory(out long there) || there - bytes < Spare(_acc)))
        {
            _free -= await TakeAsync(_free, ct).ConfigureAwait(false);
            throw new InvalidOperationException($"no room for a longer chat: it needs {bytes >> 20:N0} MB more, and the experts of one step have to stay on the device ({DeviceBytes >> 20:N0} MB). Begin a new chat, or load the model with a smaller contextTokens.");
        }
        _free = Math.Max(0, _free - bytes);
    }

    /// <summary>An open pool has <paramref name="bytes"/> together with what the chat's later rows will take.</summary>
    internal void BeginLending(long bytes) { LendsToChat = CanGive; _free = Math.Max(0, bytes - _pool!.Sum(p => p.HeldBytes)); }

    /// <summary>The chat's K/V rows have given <paramref name="bytes"/> back: experts get them.</summary>
    internal async Task ReturnAsync(long bytes, CancellationToken ct = default)
    {
        if (!LendsToChat || bytes <= 0) return;
        _free += bytes; _free -= await TakeAsync(_free, ct).ConfigureAwait(false);
    }

    /// <summary>Opens a store made by <see cref="ForModel"/>, after everything else of the model is on the device: a pool of <paramref name="cacheBytes"/>, or
    /// (null) of what is free now less <see cref="Reserve"/>.</summary>
    public void OpenFor(long? cacheBytes)
    {
        long bytes; bool lends = false;
        if (cacheBytes is long given) bytes = given;
        else if (_acc.TryGetFreeMemory(out long free))
        {
            bytes = free - Reserve;
            if (_later > 0)
            {
                // the longest chat has to fit beside the smallest pool (too little memory for that throws here, as without a store that grows)
                PartsIn(bytes, _atOnce); long all = _later + _besidesLater, least = PartsIn(bytes + all, _atOnce).Sum(p => _atOnce * p.SlotBytes + PieceBytes + Rounding);
                if (bytes >= least) { lends = true; bytes += all; Reserve -= all; KvReserve -= _later; }
            }
        }
        else throw new InvalidOperationException("the device no longer reports its free memory");
        Open(bytes, _atOnce); if (lends) BeginLending(bytes);
        Console.WriteLine($"[ExpertStore] {Slots} of {_poolParts.Sum(p => p.Blocks.Length) * Experts} experts on the device ({DeviceBytes >> 20} MB: {string.Join(" + ", _poolParts.Select(p => $"{p.Slots} of {p.SlotBytes} bytes for {p.Blocks.Length} blocks"))}); {(_file != null ? "the others stay in the model's file" : $"all of them in {HostBytes >> 20} MB of host memory, {PageLockedBytes >> 20} MB page-locked")}{(_ring == null ? "" : $", the others through a page-locked ring of {_ring.Bytes >> 20} MB")}");
    }

    /// <summary>What the device lacks when <paramref name="bytes"/> more have to go on it and what is kept free beside the model shall stay free; 0 or less: nothing. All of it where the device does not say what is free.</summary>
    internal long LacksFor(long bytes)
    {
        if (SaysFree is long told) return bytes - (told - KeepsFree);
        if (!_acc.TryGetFreeMemory(out long free)) return bytes;
        // back to what was allocated behind the load is always allowed, when no other program has taken the memory since
        long lacks = bytes - (free - KeepsFree); return _settled > 0 ? Math.Min(lacks, Math.Max(bytes - (_settled - _acc.AllocatedDeviceBytes), bytes - (free - Spare(_acc)))) : lacks;
    }
    private long KeepsFree => KvReserve == long.MaxValue ? Spare(_acc) : Reserve - KvReserve + _free;       // the K/V store has its part already; what is free for its later rows is not for others
    /// <summary>
    /// The model is loaded with all it keeps, and nothing has run: what is on the device now left enough for its prompts. Our own count, because the free memory Windows reports for a card moves by hundreds of MB by itself
    /// (RTX 4070: 1,390 and, a moment later, 1,062 MB with nothing allocated in between): by that alone the pool lost some hundred MB whenever a vision tower had come and gone.
    /// </summary>
    internal void Settled() => _settled = _acc.AllocatedDeviceBytes;
    private long _settled;
    /// <summary>Tests: takes the place of the device's free memory, given as what is free beside what is kept free.</summary>
    internal long? FreeToUse { set => SaysFree = value + KeepsFree; }
    private long? SaysFree;

    /// <summary>Declares one of <paramref name="block"/>'s expert tensors: <see cref="Experts"/> x <paramref name="bytesPerExpert"/> bytes, expert after expert.</summary>
    public void AddTensor(string name, int block, long bytesPerExpert)
    {
        if (_host[block].Bytes.Length > 0 || _pool != null) throw new InvalidOperationException($"'{name}': block {block} is already being filled");
        if (bytesPerExpert <= 0) throw new ArgumentOutOfRangeException(nameof(bytesPerExpert), $"'{name}': {bytesPerExpert} bytes an expert");
        var h = _host[block];
        _parts.Add(name, new Part { Block = block, Bytes = bytesPerExpert, Offset = h.ExpertBytes });
        h.LastOffset = h.ExpertBytes;
        h.ExpertBytes += (bytesPerExpert + Align - 1) / Align * Align;
    }

    /// <summary>Reads a declared tensor's bytes from <paramref name="source"/> (positioned at its first byte) into host memory.</summary>
    public async Task FillAsync(string name, Stream source, CancellationToken ct = default)
    {
        var part = _parts[name];
        var h = _host[part.Block];
        if (h.Bytes.Length == 0) AllocateHost(h, part.Block);
        // The file has a tensor's experts behind each other, host memory has an expert's tensors behind each other. Many experts are read at once, and while they go to their places the next ones are read already.
        int bytes = checked((int)part.Bytes), atOnce = (int)Math.Clamp(FillAtOnce / part.Bytes, 1, Experts);
        byte[] now = System.Buffers.ArrayPool<byte>.Shared.Rent(checked(atOnce * bytes)), next = System.Buffers.ArrayPool<byte>.Shared.Rent(atOnce * bytes); Task? reads = null;
        Task Read(byte[] into, int first) => first >= Experts ? Task.CompletedTask : source.ReadExactlyAsync(into.AsMemory(0, Math.Min(atOnce, Experts - first) * bytes), ct).AsTask();
        try
        {
            reads = Read(next, 0);
            for (int first = 0; first < Experts; first += atOnce)
            {
                await reads.ConfigureAwait(false); (now, next) = (next, now);
                reads = Read(next, first + atOnce);
                for (int e = first; e < Math.Min(first + atOnce, Experts); e++) now.AsSpan((e - first) * bytes, bytes).CopyTo(h.Bytes.AsSpan((int)(e * h.ExpertBytes + part.Offset)));
            }
        }
        finally
        {
            // a read that still runs writes into its buffer: nobody else may get it before
            if (reads != null) try { await reads.ConfigureAwait(false); } catch { }
            System.Buffers.ArrayPool<byte>.Shared.Return(now); System.Buffers.ArrayPool<byte>.Shared.Return(next);
        }
        part.Filled = true;
    }

    /// <summary>The bytes <see cref="FillAsync"/> reads at once (tests set less). One expert at a time, 0.7 MB, a disk that has 250 MB/s for large reads gave 216 (Lore, 12-28, the 20.9 GB of experts of Qwen4-35B-A3B: 97 of 117 s of its load).</summary>
    internal static int FillAtOnce = 8 << 20;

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

    // ---- experts that stay in the model's file ----

    /// <summary>Whether a model's experts stay in its file instead of going to host memory; null = <see cref="ChooseFile"/> decides. GGUF_MOE_IN_FILE=1 / 0 sets it.</summary>
    internal static bool? StayInFile = Environment.GetEnvironmentVariable("GGUF_MOE_IN_FILE") switch { "1" => true, "0" => false, _ => null };

    /// <summary>Tests: the host memory that is free and the whole of it, instead of what .NET says.</summary>
    internal static (long Free, long All)? HostMemory;

    /// <summary>The loader leaves this store's experts in the model's file (<see cref="LeaveInFile"/>) instead of filling host memory with them. Decided once, before the first is loaded: loading changes what is free.</summary>
    public bool StaysInFile { get; private set; }

    /// <summary>
    /// In a browser the experts stay in the file when its stream reads ranges: a tab holds about 15 GB of arrays and .NET in it 4; the experts of a 35B model have 14 to 24. The system keeps what was read of the file in memory outside
    /// the tab, and reading it there takes no longer than copying it from an array (measured by Lore, Plans/qwen4-browser-2026-12-23.md).
    /// On the desktop they stay there when host memory has no room for them beside an eighth of all of it, and the model comes from files on this machine. That is slower than host memory (Plans/qwen4-public-2026-12-23.md).
    /// </summary>
    private static bool ChooseFile(GGUFModel model, long expertBytes)
    {
        if (StayInFile is bool set) return set;
        if (OperatingSystem.IsBrowser()) return model.SourceStream is Hub.IRangeReadStream;
        if (model.SourceStream == null || !model.ConcurrentReads) return false;      // in memory already, or from the network
        var (free, all) = HostMemory ?? HostRoom.Free(); long need = expertBytes + all / 8;
        if (need <= free) return false;
        if (HostMemory == null && need <= all) free = HostRoom.FreeAfterCollection(need);
        return need > free;
    }

    private GGUFModel? _file;
    /// <summary>The experts are read from the model's file when a step needs them: steps have to await (<see cref="EnsureResidentAsync"/>, <see cref="PromptBatchAsync"/>), and the file must stay open as long as the store.</summary>
    public bool FromFile => _file != null;

    /// <summary>Instead of <see cref="FillAsync"/>: a declared tensor's bytes stay in <paramref name="model"/>'s source. For all tensors or for none.</summary>
    public void LeaveInFile(string name, GGUFModel model)
    {
        var part = _parts[name]; var tensor = Array.Find(model.Tensors, t => t.Name == name) ?? throw new KeyNotFoundException($"The GGUF model has no tensor '{name}'.");
        if (HostBytes > 0 || (_file ?? model) != model) throw new InvalidOperationException($"'{name}': other experts are in host memory or in another file");
        long bytes = GGMLTypes.TypeSize(tensor.Type, model.GetTensorElementCount(tensor));
        if (bytes != part.Bytes * Experts || part.Bytes > int.MaxValue) throw new ArgumentException($"'{name}': {bytes} bytes in the file, expected {Experts} experts of {part.Bytes}", nameof(name));
        _file = model; part.InFile = tensor; part.Filled = true;
    }

    /// <summary><see cref="EnsureResident"/> for a store of either kind. Experts in the file are read, all missing ones in one call, and are written to their slots when the task
    /// ends; in a browser their bytes do not pass .NET's memory. The store takes no other call meanwhile.</summary>
    public async Task EnsureResidentAsync(int block, ReadOnlyMemory<int> experts, ReadOnlyMemory<int> uses = default, int tokens = 1)
    {
        if (_file == null) { EnsureResident(block, experts.Span, uses.Span, tokens); return; }
        if (AdmitStep(block, experts.Span, uses.Span, tokens)) await ReadMissingAsync(block, experts, 0, experts.Length).ConfigureAwait(false);
    }

    /// <summary><see cref="PromptBatch"/> for a store of either kind.</summary>
    public async Task PromptBatchAsync(int count)
    {
        if (_file == null) { PromptBatch(count); return; }
        if (_promptBlock < 0 || count > _openCount) throw new InvalidOperationException($"{count} of {_openCount} experts, block {_promptBlock}: BeginPrompt comes first");
        await ReadMissingAsync(_promptBlock, _openExperts, _promptSent, count).ConfigureAwait(false);
        _promptSent = Math.Max(_promptSent, count);
    }

    /// <summary>The most bytes one call reads of the experts a prompt misses (tests set less).</summary>
    internal static long ReadAtOnce = Hub.SharedReadMemory.Largest;

    // reads the missed ones of experts[from .. to) into their slots (_slots, _missed): one call for all tensors of the block, expert after expert. The policy counts them as resident already: when reading fails, it has to forget them
    private async Task ReadMissingAsync(int block, ReadOnlyMemory<int> experts, int from, int to)
    {
        var at = Enumerable.Range(from, Math.Max(0, to - from)).Where(i => _missed[i]).ToArray();
        if (at.Length == 0) return;
        int[] missing = Array.ConvertAll(at, i => experts.Span[i]), slots = Array.ConvertAll(at, i => _slots[i]);
        var tensors = _parts.Values.Where(p => p.Block == block).OrderBy(p => p.Offset).ToArray(); int part = _partOf[block], expertBytes = 0; var target = _pool![part];
        // where in a slot, where in an expert's bytes as they are read. Tensors that touch in the slot are written at once: all three when their sizes are multiples of 256, as Qwen4's are
        var runs = new List<(long Place, int Start, int Bytes)>();
        foreach (var t in tensors)
        {
            int bytes = (int)t.Bytes;
            if (runs.Count > 0 && runs[^1].Place + runs[^1].Bytes == t.Offset) runs[^1] = (runs[^1].Place, runs[^1].Start, runs[^1].Bytes + bytes);
            else runs.Add((t.Offset, expertBytes, bytes));
            expertBytes += bytes;
        }
        // a prompt misses up to all experts of a block, 350 MB of Qwen4's: in parts that fit into the memory reads use again and again
        int atOnce = (int)Math.Max(1, ReadAtOnce / expertBytes);
        try
        {
          for (int first = 0; first < missing.Length; first += atOnce)
          {
            int count = Math.Min(atOnce, missing.Length - first);
            var pieces = missing.Skip(first).Take(count).SelectMany(e => tensors.Select(t => (t.InFile!, e, (int)t.Bytes))).ToArray();
            using var all = await _file!.ReadPiecesAsync(pieces).ConfigureAwait(false);
            byte[]? host = null;
            if (all == null) await _file.ReadPiecesAsync(pieces, host = new byte[count * expertBytes]).ConfigureAwait(false);
            for (int i = first; i < first + count; i++)
                foreach (var (place, start, bytes) in runs)
                {
                    int read = (i - first) * expertBytes + start; long slot = (slots[i] - _firstSlot[part]) * _poolParts[part].SlotBytes;
                    if (host != null) target.View.SubView(slot + place, bytes).BaseView.CopyFromCPU(ref host[read], bytes);
                    else { using var one = all!.SubArray(read, read + bytes); ((IBrowserMemoryBuffer)target.Buffer).CopyFromJS(one, slot + place); }
                }
            UploadedBytes += (long)count * expertBytes;
          }
        }
        catch
        {
            foreach (int e in missing) _policy!.Forget(block, e);
            throw;
        }
    }

    // Windows lets the GPU lock about half of the RAM (NV1080: refused after 15.0 GB of 31.9). One refusal is the answer for the rest: every further try
    // allocates its array before CUDA refuses it, and that garbage comes on top of a load that fills the RAM.
    private bool _lockRefused = Environment.GetEnvironmentVariable("GGUF_MOE_PAGELOCK") == "0";
    /// <summary>A/B and tests: this store's host memory stays pageable, as after a refusal. Set before the first tensor is filled.</summary>
    internal bool Pageable { set => _lockRefused = value; }

    private const int RingSlots = 8;
    private UploadRing? _ring;                        // CUDA: the way to the device for blocks that are not page-locked
    private bool _ringTried = Environment.GetEnvironmentVariable("GGUF_MOE_RING") == "0";
    /// <summary>A/B and tests: experts in pageable memory are left to the driver's own copy, as with GGUF_MOE_RING=0. Set before the first tensor is filled.</summary>
    internal bool DriverCopies { set => _ringTried = value; }
    /// <summary>Bytes uploaded from pageable memory through a page-locked ring (<see cref="UploadRing"/>).</summary>
    public long RingBytes { get; private set; }

    private void AllocateHost(HostBlock h, int block)
    {
        long bytes = h.ExpertBytes * Experts;
        if (bytes > Array.MaxLength) throw new NotSupportedException($"block {block}'s experts are {bytes} bytes; one block is one host array (at most {Array.MaxLength})");
        // before the first block: once Windows has refused to lock more, it refuses the ring too. Whether a block will need it is known only when all are filled (Open)
        if (!_ringTried && _acc is CudaAccelerator cuda)
        {
            _ringTried = true;
            try { _ring = new UploadRing(cuda, checked((int)_host.Max(b => b.ExpertBytes)), RingSlots); }
            catch (Exception ex) when (ex is not OutOfMemoryException) { Console.WriteLine($"[ExpertStore] no page-locked ring ({ex.Message}): the driver copies what is in pageable memory"); }
        }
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

    /// <summary>
    /// Divides <paramref name="deviceBytes"/> between blocks whose experts have <paramref name="expertBytes"/>[b] bytes (0: none here). A slot has the size of its part's largest expert, so blocks of different sizes
    /// get parts of their own: with one slot size, Qwen4-35B UD-Q2_K_XL (1.25, 1.36 and, in one block, 1.77 MB) left 26 % of a pool unused, UD-Q4_K_XL 9 %. Every block brings the same number of slots, because
    /// every block needs the same number of experts a token; a part has at least <paramref name="minSlots"/>. On real routing (Lore, 5,040 tokens, 4 to 8 GB) that misses at most 1 % more often than one pool in
    /// which every expert takes its own bytes only. Memory that is too small for parts is one part, whose slots fit every block. A part larger than <paramref name="maxBuffer"/>, the largest device buffer, is divided again, its blocks dealt out in turn: neighbours in a walk then lie in different buffers.
    /// Empty: some block would have fewer than <paramref name="minSlots"/> slots.
    /// </summary>
    internal static PoolPart[] Divide(IReadOnlyList<long> expertBytes, int experts, long deviceBytes, long maxBuffer, int minSlots)
    {
        var used = Enumerable.Range(0, expertBytes.Count).Where(b => expertBytes[b] > 0).ToArray();
        var sizes = used.GroupBy(b => expertBytes[b]).OrderByDescending(g => g.Key).Select(g => (Bytes: g.Key, Blocks: g.ToArray())).ToArray();
        long[]? slots = Shares(sizes, experts, deviceBytes, minSlots);
        if (slots == null)
        {
            sizes = new[] { (sizes[0].Bytes, used) };
            slots = new[] { Math.Min(deviceBytes / sizes[0].Bytes, (long)experts * used.Length) };
        }
        var parts = new List<PoolPart>();
        for (int i = 0; i < sizes.Length; i++)
        {
            var (bytes, blocks) = sizes[i]; long most = maxBuffer / bytes; int buffers = 1;
            long Of(int count) => slots[i] * count / blocks.Length;
            while (buffers < blocks.Length && Of((blocks.Length + buffers - 1) / buffers) > most) buffers++;
            for (int k = 0; k < buffers; k++)
            {
                var own = blocks.Where((_, n) => n % buffers == k).ToArray(); int has = checked((int)Math.Min(most, Of(own.Length)));
                if (has < minSlots) return Array.Empty<PoolPart>();
                parts.Add(new PoolPart(own, bytes, has));
            }
        }
        return parts.ToArray();
    }

    // Slots by size of expert: the same number a block, but at least `least` a size. Null: too little memory for that, or only one size
    private static long[]? Shares((long Bytes, int[] Blocks)[] sizes, int experts, long deviceBytes, int least)
    {
        if (sizes.Length < 2) return null;
        var slots = new long[sizes.Length]; long left = deviceBytes;
        while (true)
        {
            long ofBlocks = 0;                          // bytes of one slot for each block whose share is still open
            for (int i = 0; i < sizes.Length; i++) if (slots[i] == 0) ofBlocks += sizes[i].Bytes * sizes[i].Blocks.Length;
            if (left < 0) return null;
            if (ofBlocks == 0) return slots;
            double perBlock = Math.Min(experts, left / (double)ofBlocks); bool raised = false;
            for (int i = 0; i < sizes.Length; i++)
                if (slots[i] == 0 && perBlock * sizes[i].Blocks.Length < least) { slots[i] = least; left -= least * sizes[i].Bytes; raised = true; }
            if (raised) continue;
            for (int i = 0; i < sizes.Length; i++) if (slots[i] == 0) slots[i] = (long)(perBlock * sizes[i].Blocks.Length);
            return slots;
        }
    }

    /// <summary>Allocates the device pool: as many slots as fit in <paramref name="deviceBytes"/> (never more than there are experts).</summary>
    /// <param name="minSlots">The most experts one step needs at once; fewer slots than this is an error here instead of in the middle of a run.</param>
    public void Open(long deviceBytes, int minSlots)
    {
        if (_pool != null) throw new InvalidOperationException("the store is already open");
        foreach (var (name, p) in _parts) if (!p.Filled) throw new InvalidOperationException($"'{name}' was declared but never filled");
        foreach (var h in _host) SlotBytes = Math.Max(SlotBytes, h.ExpertBytes);
        if (SlotBytes == 0) throw new InvalidOperationException("the store holds no tensors");
        if (_file != null && _parts.Values.Any(p => p.InFile == null)) throw new InvalidOperationException("some experts are in host memory, others in the model's file");
        OpenParts(PartsIn(deviceBytes, minSlots)); _atOnce = minSlots;
        // page-locked and pageable blocks in one store: the latter cost about twice as much to bring back (RTX 2060: 220 against 440 us)
        if (PageLockedBytes > 0) for (int b = 0; b < Blocks; b++) if (_host[b].Lock == null && _host[b].ExpertBytes > 0) _policy!.SetDearness(b, 1);
    }

    /// <summary>Whether a pool of this size could be opened: one step of every block has to fit.</summary>
    internal bool CanBe(long deviceBytes) => deviceBytes > 0 && Parts(deviceBytes, _atOnce).Length > 0;
    private PoolPart[] Parts(long deviceBytes, int minSlots) => Divide(_host.Select(h => h.ExpertBytes).ToArray(), Experts, deviceBytes, MaxPartBytes ?? _acc.MaxBufferLengthInBytes, minSlots);

    private PoolPart[] PartsIn(long deviceBytes, int minSlots)
    {
        var parts = Parts(deviceBytes, minSlots);
        if (parts.Length == 0)
            throw new InvalidOperationException($"{deviceBytes >> 20} MB of device memory holds {deviceBytes / SlotBytes} experts of {SlotBytes} bytes; a step needs {minSlots}" + (deviceBytes / SlotBytes < minSlots ? "" : $", in every block, and one device buffer has at most {MaxPartBytes ?? _acc.MaxBufferLengthInBytes} bytes"));
        return parts;
    }

    private void OpenParts(PoolPart[] parts)
    {
        _poolParts = parts; _partOf = new int[Blocks]; _firstSlot = new int[_poolParts.Length]; // growing memory comes in multiples of 2 MB: nothing for a pool that is smaller than one piece
        var cuda = InPlace && parts.Sum(p => p.Slots * p.SlotBytes) >= PieceBytes && _acc.SupportsGrowingBuffers() ? (CudaAccelerator)_acc : null;
        int[] most = parts.Select(p => cuda == null ? p.Slots : p.Blocks.Length * Experts).ToArray();      // addresses for every expert cost nothing
        for (int p = 0; p < _poolParts.Length; p++) { foreach (int b in _poolParts[p].Blocks) _partOf[b] = p; if (p > 0) _firstSlot[p] = _firstSlot[p - 1] + most[p - 1]; }
        if (_ring != null && _host.All(h => h.Lock != null || h.ExpertBytes == 0)) { _ring.Dispose(); _ring = null; }      // never used
        var pool = new List<MemoryBuffer1D<byte, Stride1D.Dense>>();
        try { for (int p = 0; p < parts.Length; p++) pool.Add(cuda == null ? _acc.Allocate1D<byte>(parts[p].Slots * parts[p].SlotBytes) : cuda.AllocateGrowing1D<byte>(most[p] * parts[p].SlotBytes, parts[p].Slots * parts[p].SlotBytes, PieceBytes)); }
        catch { foreach (var b in pool) b.Dispose(); throw; }
        _pool = pool.ToArray();
        _policy = new ExpertSlotPolicy(Experts, _partOf, _poolParts.Select(p => p.Slots).ToArray(), _halfLife, most);
    }

    /// <summary>A/B: false makes the pool of ordinary buffers on CUDA too, which has to close and open again for another size (env GGUF_MOE_IN_PLACE=0). Read when a pool opens.</summary>
    internal static bool InPlace = Environment.GetEnvironmentVariable("GGUF_MOE_IN_PLACE") != "0";

    /// <summary>How often the pool got another size where it was (tests).</summary>
    internal int ResizedInPlace { get; private set; }

    /// <summary>
    /// <see cref="ResizeAsync"/> for a pool of growing buffers (CUDA): slots come and go at its end, every other expert stays where it is, and recorded steps stay valid. Experts of more use in the slots that go are copied on the device to slots that stay.
    /// Parts that get smaller give their memory first, then <paramref name="between"/> runs, then the others grow. With <paramref name="bring"/> the free slots are filled with the experts of most use so far; otherwise as they are needed.
    /// </summary>
    private async Task ResizeInPlaceAsync(PoolPart[] to, Func<Task>? between, bool bring)
    {
        var before = _poolParts.Select(p => p.Slots).ToArray(); ResizedInPlace++;
        void Resize(int p, int slots)
        {
            var part = _poolParts[p]; if (slots == part.Slots) return; var buffer = (CudaGrowingBuffer1D<byte>)_pool![p]; long size = part.SlotBytes;
            if (slots > part.Slots) buffer.Grow(slots * size);          // the memory first: without it the pool stays as it is
            foreach (var (from, target) in _policy!.Resize(p, slots)) buffer.View.SubView((target - _firstSlot[p]) * size, size).CopyFrom(buffer.View.SubView((from - _firstSlot[p]) * size, size));
            _poolParts[p] = part with { Slots = slots }; if (slots < part.Slots) buffer.Shrink(slots * size);
        }
        _poolParts = (PoolPart[])_poolParts.Clone();
        for (int p = 0; p < to.Length; p++) if (to[p].Slots < before[p]) Resize(p, to[p].Slots);
        bool failed = true;
        try { if (between != null) await between().ConfigureAwait(false); for (int p = 0; p < to.Length; p++) if (to[p].Slots > before[p]) Resize(p, to[p].Slots); failed = false; }
        finally
        {
            // back to the old size, as far as there is memory for it: what failed has its own error, and a smaller pool is one that works
            if (failed) { try { for (int p = 0; p < to.Length; p++) Resize(p, before[p]); } catch (CudaException) { } if (bring) await BringAsync(_policy!.Refill(), default).ConfigureAwait(false); }
        }
        if (bring) await BringAsync(_policy!.Refill(), default).ConfigureAwait(false);
    }

    /// <summary>Whether the pool can change its size where it is: <see cref="GiveAsync"/> and <see cref="TakeAsync"/> do nothing otherwise.</summary>
    internal bool CanGive => _pool is { Length: > 0 } p && p[0] is CudaGrowingBuffer1D<byte>;

    /// <summary>
    /// Gives at least <paramref name="bytes"/> of device memory back between two tokens, for what grows beside the pool (the memory of a chat), or as much as it can: every block keeps the slots of one step. Returns what the device has more now.
    /// </summary>
    internal Task<long> GiveAsync(long bytes, CancellationToken ct = default) => ChangeAsync(-bytes, ct);

    /// <summary>The opposite: at most <paramref name="bytes"/> more for the pool, filled as experts are needed. The caller knows that they are free. Returns what the device has less now.</summary>
    internal async Task<long> TakeAsync(long bytes, CancellationToken ct = default) => -await ChangeAsync(bytes, ct).ConfigureAwait(false);

    private async Task<long> ChangeAsync(long bytes, CancellationToken ct)
    {
        if (!CanGive || bytes == 0) return 0;
        ObjectDisposedException.ThrowIf(_disposed, this); if (_roundStart >= 0) throw new InvalidOperationException("a prompt is running"); ct.ThrowIfCancellationRequested();
        long had = _pool!.Sum(p => p.HeldBytes), size = DeviceBytes; var to = (PoolPart[])_poolParts.Clone();
        for (int p = 0; p < to.Length; p++)
        {
            // each part changes by its share; what goes is rounded up to whole pieces of its buffer, what comes down
            long share = (long)((double)bytes * to[p].Slots * to[p].SlotBytes / size), slot = to[p].SlotBytes, now = to[p].Slots * slot;
            long slots = bytes < 0 ? (now + share - PieceBytes) / slot : Math.Max(to[p].Slots, (now + share - Rounding) / slot);
            to[p] = to[p] with { Slots = (int)Math.Clamp(slots, Math.Min(_atOnce, to[p].Slots), (long)to[p].Blocks.Length * Experts) };
        }
        AbandonOpenStep(); _unasked.Clear(); if (_arriving.Count > 0) JoinSide();
        await _acc.SynchronizeAsync().ConfigureAwait(false); _side?.Synchronize();
        await ResizeInPlaceAsync(to, null, false).ConfigureAwait(false); return had - _pool!.Sum(p => p.HeldBytes);
    }
    private const long PieceBytes = 8 << 20, Rounding = 2 << 20;       // a growing buffer comes in pieces of this size, and its end in multiples of 2 MB

    /// <summary>
    /// Closes the pool, lets <paramref name="between"/> use the memory, and opens one of <paramref name="deviceBytes"/>: for something that has to go on the device beside a model that is loaded. Every expert has a copy outside, so nothing is
    /// saved first; the experts of most use so far come back, the rest when they are needed. The smaller pool is checked BEFORE anything is closed: too few bytes for one step throw, and the store stays as it is. When
    /// <paramref name="between"/> fails, a pool of the old size is opened again and its error goes on. The store takes no other call meanwhile, and no recorded step may refer to the old pool: drop it first.
    /// </summary>
    internal async Task ResizeAsync(long deviceBytes, Func<Task>? between = null, CancellationToken ct = default)
    {
        var old = _policy ?? throw new InvalidOperationException("the store is not open"); ObjectDisposedException.ThrowIf(_disposed, this);
        if (_roundStart >= 0) throw new InvalidOperationException("a prompt is running");
        var before = _poolParts; var parts = PartsIn(deviceBytes, _atOnce); ct.ThrowIfCancellationRequested();
        AbandonOpenStep(); _unasked.Clear(); if (_arriving.Count > 0) JoinSide();
        await _acc.SynchronizeAsync().ConfigureAwait(false); _side?.Synchronize();
        // the same parts with other sizes: as long as the pool is not so small that its parts become one
        if (_pool![0] is CudaGrowingBuffer1D<byte> && parts.Length == before.Length && parts.Zip(before).All(x => x.First.SlotBytes == x.Second.SlotBytes && x.First.Blocks.AsSpan().SequenceEqual(x.Second.Blocks))) { await ResizeInPlaceAsync(parts, between, true).ConfigureAwait(false); return; }
        foreach (var b in _pool!) b.Dispose();
        _pool = null; if (InferenceSession.TraceWeightLoad) { await _acc.SynchronizeAsync().ConfigureAwait(false); Console.WriteLine($"[pool] closed, {deviceBytes >> 20:N0} MB asked for: {(_acc.TryGetFreeMemory(out long f) ? f >> 20 : -1):N0} MB free, {_acc.AllocatedDeviceBytes >> 20:N0} allocated"); }
        try { if (between != null) await between().ConfigureAwait(false); }
        catch { await Reopen(before).ConfigureAwait(false); throw; }
        await Reopen(parts).ConfigureAwait(false);

        async Task Reopen(PoolPart[] to) { OpenParts(to); await BringAsync(_policy!.Follow(old), default).ConfigureAwait(false); }
    }

    /// <summary>
    /// Puts the experts this step of <paramref name="block"/> runs (distinct ids) on the device: hits cost nothing, misses are queued as uploads. Their
    /// <see cref="View"/>s stay valid for kernels launched before the next call. A step of several <paramref name="tokens"/>: <paramref name="uses"/>[i] of
    /// them picked expert i.
    /// </summary>
    public void EnsureResident(int block, ReadOnlySpan<int> experts, ReadOnlySpan<int> uses = default, int tokens = 1)
    {
        if (_file != null) throw new InvalidOperationException("the experts are in the model's file: EnsureResidentAsync");
        if (!AdmitStep(block, experts, uses, tokens)) return;
        int n = experts.Length;
        var h = _host[block];
        int done = 0;
        try
        {
            for (; done < n; done++)
            {
                if (!_missed[done]) continue;
                Upload(null, h, experts[done], _slots[done], 0, h.ExpertBytes);
            }
        }
        catch
        {
            // the policy already counts these as resident: a later step would read a slot nothing was written to
            for (int i = done; i < n; i++) if (_missed[i]) _policy!.Forget(block, experts[i]);
            throw;
        }
    }

    // gives a step's experts their slots (_slots); true when some are not there yet (_missed)
    private bool AdmitStep(int block, ReadOnlySpan<int> experts, ReadOnlySpan<int> uses, int tokens)
    {
        var policy = _policy ?? throw new InvalidOperationException("the store is not open");
        ObjectDisposedException.ThrowIf(_disposed, this);
        AbandonOpenStep();
        _unasked.Clear();
        if (_arriving.Count > 0) JoinSide();           // sent ahead on the second stream: the caller's kernels may read them, and this step's uploads may take their slots
        int n = experts.Length;
        if (_slots.Length < n) { _slots = new int[n]; _missed = new bool[n]; }
        return policy.Admit(block, experts, _slots, _missed, uses, tokens) > 0;
    }

    // Queues the upload of an expert's bytes [from, from + bytes) to its slot, on the default stream (null) or another one
    private void Upload(CudaStream? stream, HostBlock h, int expert, int slot, long from, long bytes)
    {
        int part = _partOf[h.Block]; var to = _pool![part].View.SubView((slot - _firstSlot[part]) * _poolParts[part].SlotBytes + from, bytes).BaseView; long at = expert * h.ExpertBytes + from;
        if (h.Lock == null && _ring != null)
        {
            _ring.Upload(stream ?? (CudaStream)_acc.DefaultStream, h.Bytes.AsSpan((int)at, (int)bytes), to);
            RingBytes += bytes;
        }
        else if (stream != null) to.CopyFromCPUUnsafeAsync(stream, ref h.Bytes[at], bytes);
        else to.CopyFromCPUUnsafeAsync(ref h.Bytes[at], bytes);
        UploadedBytes += bytes;
    }

    // ---- a decode step's misses on a second stream, while the default stream computes (CUDA) ----

    /// <summary>A/B: false uploads every miss on the default stream, which computes nothing meanwhile (env GGUF_MOE_OVERLAP=0).</summary>
    internal static bool UploadBeside = Environment.GetEnvironmentVariable("GGUF_MOE_OVERLAP") != "0";
    /// <summary>Steps whose misses were uploaded beside the default stream's kernels.</summary>
    public long StepsBeside { get; private set; }

    private CudaStream? _side;
    private int _openBlock = -1;                      // a step between TryAdmitBeside and JoinLastPart; its slots and misses are in _slots and _missed
    private int[] _openExperts = Array.Empty<int>();
    private int _openCount;
    private bool _firstPartSent, _lastPartSent;
    private bool[] _late = Array.Empty<bool>();       // the open step's experts that kernels must wait for: its misses, and what a prompt sent ahead and nothing waited for yet
    private readonly List<int> _arriving = new();     // the slots of the latter
    private readonly HashSet<int> _unasked = new();   // slots filled ahead for a prompt whose expert no part has asked for (the count SentAheadUsed)

    /// <summary>
    /// <see cref="EnsureResident"/> for a step that can start with the experts that are there. True: <paramref name="late"/> (valid until the next step)
    /// marks the ones that are not yet, and they arrive in two parts, every tensor before <paramref name="last"/> and then <paramref name="last"/>. The caller
    /// launches what needs no missing expert, calls <see cref="JoinFirstPart"/>, launches what reads their first tensors, calls <see cref="JoinLastPart"/>, launches
    /// the rest: all on the default stream, which waits for the parts on the device. False: every expert can be used at once, as after <see cref="EnsureResident"/>.
    /// </summary>
    /// <remarks>
    /// The second stream first waits for what the default stream was given so far, so a slot is not overwritten under a kernel that still reads it. That
    /// wait is queued BEFORE the caller's launches: an upload from pageable memory may block the host until its stream is idle.
    /// </remarks>
    public bool TryAdmitBeside(int block, ReadOnlySpan<int> experts, string last, out ReadOnlySpan<bool> late, ReadOnlySpan<int> uses = default, int tokens = 1)
    {
        late = default;
        if (_file != null) throw new InvalidOperationException("the experts are in the model's file: EnsureResidentAsync");
        var h = _host[block];
        if (!UploadBeside || _acc.DefaultStream is not CudaStream main || h.LastOffset == 0 || _parts[last].Offset != h.LastOffset)
        {
            EnsureResident(block, experts, uses, tokens);
            return false;
        }
        var policy = _policy ?? throw new InvalidOperationException("the store is not open");
        ObjectDisposedException.ThrowIf(_disposed, this);
        AbandonOpenStep();
        int n = experts.Length;
        if (_slots.Length < n) { _slots = new int[n]; _missed = new bool[n]; }
        if (_openExperts.Length < n) _openExperts = new int[n];
        if (_late.Length < n) _late = new bool[n];
        experts.CopyTo(_openExperts); _openCount = n;
        int misses = policy.Admit(block, experts, _slots, _missed, uses, tokens), lates = misses;
        for (int i = 0; i < n; i++)
        {
            _late[i] = _missed[i];
            if (!_missed[i] && _arriving.Contains(_slots[i])) { _late[i] = true; lates++; SentAheadUsed++; }
        }
        _unasked.Clear();
        _openBlock = misses > 0 ? block : -1;         // from here on an exception must not leave its misses marked as resident
        _firstPartSent = _lastPartSent = misses == 0;
        _side ??= (CudaStream)_acc.CreateStream();
        if (misses > 0) _side.WaitFor(main);          // whoever gave up a slot is read by no kernel launched after this
        if (lates == 0) return false;
        _openBlock = block;
        if (h.Lock != null && misses > 0) SendFirstPart();     // page-locked: the call returns at once and the copy runs from here on
        StepsBeside++;
        late = _late.AsSpan(0, n);
        return true;
    }

    /// <summary>Kernels launched on the default stream from now on see the missing experts' tensors before the last one.</summary>
    public void JoinFirstPart()
    {
        if (_openBlock < 0) throw new InvalidOperationException("no step is open (TryAdmitBeside returned false)");
        if (!_firstPartSent) SendFirstPart();
        JoinSide();
        if (_host[_openBlock].Lock != null) SendLastPart();     // costs the host nothing. From pageable memory the host copies: the caller launches first what needs the first part only
    }

    /// <summary>Kernels launched on the default stream from now on see all of the step's experts.</summary>
    public void JoinLastPart()
    {
        if (_openBlock < 0) throw new InvalidOperationException("no step is open (TryAdmitBeside returned false)");
        if (!_lastPartSent) SendLastPart();
        JoinSide();
        _openBlock = -1;
    }

    // the default stream waits for everything the second one was given so far
    private void JoinSide() { ((CudaStream)_acc.DefaultStream).WaitFor(_side!); _arriving.Clear(); }

    /// <summary>Experts a prompt uploaded before their block asked for them (<see cref="EndPrompt"/>), and how many of them it, or the decode step after it, then needed.</summary>
    public long SentAhead { get; private set; }
    public long SentAheadUsed { get; private set; }
    /// <summary>Blocks that a prompt passed with all of its parts, up to the last one's <see cref="EndPrompt"/>: only then may the block's experts be evicted again.</summary>
    public long BlocksWalked { get; private set; }

    private void SendFirstPart() { Send(0, _host[_openBlock].LastOffset); _firstPartSent = true; }
    private void SendLastPart() { Send(_host[_openBlock].LastOffset, _host[_openBlock].ExpertBytes); _lastPartSent = true; }

    // bytes [from, to) of every missing expert of the open step
    private void Send(long from, long to)
    {
        var h = _host[_openBlock];
        for (int i = 0; i < _openCount; i++)
        {
            if (_missed[i]) Upload(_side!, h, _openExperts[i], _slots[i], from, to - from);
        }
    }

    // ---- a prompt ----
    /// <summary>
    /// Parts of a prompt that are under way together: all of them pass one block, then all pass the next (<see cref="InferenceSession.PromptChunk"/>). So a block's experts are uploaded once for all of
    /// them, and the next block's travel while they compute. Between two blocks a part keeps little more than its residual, 32 KB a token in Qwen4 against 370 KB inside a run. Longer prompts take
    /// several rounds. Env GGUF_MOE_PARTS_TOGETHER; 1 = each part through all blocks before the next one starts.
    /// </summary>
    internal static int PartsTogether = int.TryParse(Environment.GetEnvironmentVariable("GGUF_MOE_PARTS_TOGETHER"), out int together) && together > 0 ? together : 4;

    private int _promptBlock = -1, _promptSent;       // a part's pass through a block, between BeginPrompt and EndPrompt, and how many of its experts were looked at for their upload
    private int _part, _partsHere = 1;                // the part that runs, and how many take turns
    private bool _again;                              // more rounds follow
    private long _roundStart = -1, _roundEnd;         // the policy's clock at the ends of the round; -1 = no round
    private bool[] _needed = Array.Empty<bool>();     // the experts the parts needed so far in the block
    private int _neededCount;

    /// <summary>Several parts of a prompt pass each block together (<see cref="BeginPart"/>): what the last one leaves is known only after it, so all of them, however short, go through <see cref="BeginPrompt"/>.</summary>
    public bool PartsTakeTurns => _partsHere > 1;

    /// <summary>Part <paramref name="part"/> of the <paramref name="parts"/> that take turns goes on; it ends <paramref name="tokens"/> tokens after the start of the round, which has
    /// <paramref name="roundTokens"/>. <paramref name="again"/>: the prompt is longer, another round follows.</summary>
    public void BeginPart(int part, int parts, bool again, int tokens, int roundTokens)
    {
        if (_policy == null) return;
        if (_roundStart < 0) _roundStart = _policy.Token;
        _part = part; _partsHere = parts; _again = again; _roundEnd = _roundStart + roundTokens;
        _policy.Token = _roundStart + tokens;
    }

    /// <summary>The round is over, or failed.</summary>
    public void EndParts()
    {
        if (_roundStart >= 0) _policy!.Token = _roundEnd;
        _roundStart = -1; _part = 0; _partsHere = 1; _again = false;
    }

    /// <summary>
    /// <see cref="EnsureResident"/> for all experts (<paramref name="uses"/>[i] of the <paramref name="tokens"/> tokens picked expert i) that a block needs for a prompt, or for a part of it. The caller
    /// goes through the list in batches, <see cref="PromptBatch"/> before the kernels of each, and <see cref="EndPrompt"/> after the last. On CUDA the uploads run on the second stream, a batch's
    /// beside the kernels of the batches before it, and from the first part's EndPrompt on the block's other experts and the next block's beside everything. Evictions follow the walk through the
    /// blocks (<see cref="ExpertSlotPolicy.AdmitPrompt"/>). False: the block's part of the pool cannot hold all of its experts, and the next block's when that uses the same part; nothing was done, call <see cref="EnsureResident"/> for each batch.
    /// </summary>
    public bool BeginPrompt(int block, ReadOnlySpan<int> experts, ReadOnlySpan<int> uses, int tokens)
    {
        int n = experts.Length;
        if (!PromptWalk || !CanWalk(block)) return false;
        var policy = _policy ?? throw new InvalidOperationException("the store is not open");
        ObjectDisposedException.ThrowIf(_disposed, this);
        AbandonOpenStep();
        if (_slots.Length < n) { _slots = new int[n]; _missed = new bool[n]; }
        if (_openExperts.Length < n) _openExperts = new int[n];
        experts.CopyTo(_openExperts); _openCount = n;
        if (_part == 0) { if (_needed.Length != Experts) _needed = new bool[Experts]; else Array.Clear(_needed); _neededCount = 0; }
        foreach (int e in experts) if (!_needed[e]) { _needed[e] = true; _neededCount++; }
        policy.AdmitPrompt(block, experts, uses, tokens, _roundStart < 0 ? policy.Token : _roundEnd, _again && NeedsMost, _partsHere > 1 || NeedsMost, _slots, _missed);
        _promptBlock = block; _promptSent = 0;
        if (UploadBeside && _acc.DefaultStream is CudaStream main)
        {
            _side ??= (CudaStream)_acc.CreateStream();
            // whoever gave up a slot for this block or the next is read by no kernel launched after this
            _side.WaitFor(main);
        }
        for (int i = 0; i < n; i++) if (_unasked.Remove(_slots[i]) && !_missed[i]) SentAheadUsed++;        // a miss got the slot of an expert that nobody asked for
        return true;
    }

    /// <summary>
    /// A/B: a short prompt, whose experts all fit in one batch, computes those the device has while the others arrive; false: it fetches first and computes then (env GGUF_MOE_HERE_FIRST). Qwen4 Q4 on an RTX 2060 (Lore, 12-29): 256 tokens
    /// miss about 3,300 experts, 6.5 to 7.4 GB in 1.5 s, and nothing was computed meanwhile. MEASURED 2026-12-30 (the same card, new prompts of 256 tokens, off / on by turns): Q4 171, 169 / 184, 184 tok/s, Q2 272, 255 / 294, 286; the same prompt again 190 / 202 and 338 / 341. The bytes sent stay the same.
    /// </summary>
    internal static bool ShortPromptsHereFirst = Environment.GetEnvironmentVariable("GGUF_MOE_HERE_FIRST") != "0";

    /// <summary>Tests: how often <see cref="HereFirst"/> changed the order.</summary>
    internal long BlocksHereFirst { get; private set; }

    /// <summary>Orders <paramref name="ids"/> (all experts by number) for a prompt that picked <paramref name="picked"/>: those of them on the device, then those on their way there, then the others. Returns how many picked ones are on the device; 0, and the order as it was,
    /// where it gains nothing: none is, or none is missing, or uploads and kernels do not run beside each other here.</summary>
    internal int HereFirst(int block, ReadOnlySpan<int> picked, int[] ids)
    {
        if (!ShortPromptsHereFirst || !PromptWalk || !UploadBeside || _policy == null || _file != null || _acc.DefaultStream is not CudaStream || !CanWalk(block)) return 0;
        var rank = new byte[Experts]; Array.Fill(rank, (byte)3); int here = 0, late = 0;
        foreach (int e in picked)
        {
            if (rank[e] != 3) continue;
            int slot = _policy.SlotOf(block, e); rank[e] = (byte)(slot < 0 ? 2 : _arriving.Contains(slot) ? 1 : 0); if (rank[e] == 0) here++; else late++;
        }
        if (here == 0 || late == 0) return 0;
        BlocksHereFirst++;
        Array.Sort(ids, (a, b) => rank[a] != rank[b] ? rank[a] - rank[b] : a - b); return here;
    }

    private bool CanWalk(int block)
    {
        int following = (block + 1) % Blocks;
        return SlotsFor(block) >= (following != block && _partOf[following] == _partOf[block] ? 2 : 1) * Experts;
    }

    /// <summary>Tests: the most bytes of a part, instead of the device's largest buffer.</summary>
    internal static long? MaxPartBytes;

    private bool NeedsMost => 4 * _neededCount >= 3 * Experts;

    /// <summary>Diagnostics (GGUFFORCED profile prefill moe): called at the points of a prompt's pass through a MoE block with the point's name and the block (-1: not known yet), on the host, between the
    /// launches before and after it. Null: nothing happens.</summary>
    internal static Action<string, int>? Mark;
    /// <summary>Whether a block's experts are in page-locked host memory.</summary>
    internal bool IsPageLocked(int block) => _host[block].Lock != null;

    /// <summary>A/B: false = a prompt's batches go through <see cref="EnsureResident"/> (env GGUF_MOE_PROMPT_WALK=0).</summary>
    internal static bool PromptWalk = Environment.GetEnvironmentVariable("GGUF_MOE_PROMPT_WALK") != "0";

    /// <summary>Kernels launched on the default stream from now on see the first <paramref name="count"/> experts of <see cref="BeginPrompt"/>'s list.</summary>
    public void PromptBatch(int count)
    {
        if (_promptBlock < 0 || count > _openCount) throw new InvalidOperationException($"{count} of {_openCount} experts, block {_promptBlock}: BeginPrompt comes first");
        bool beside = UploadBeside && _acc.DefaultStream is CudaStream, wait = false;
        var h = _host[_promptBlock];
        Mark?.Invoke("batch", _promptBlock);
        if (_file != null && _promptSent < count) throw new InvalidOperationException("the experts are in the model's file: PromptBatchAsync");
        for (; _promptSent < count; _promptSent++)
        {
            if (!_missed[_promptSent]) { wait |= _arriving.Contains(_slots[_promptSent]); continue; }
            Upload(beside ? _side : null, h, _openExperts[_promptSent], _slots[_promptSent], 0, h.ExpertBytes); wait = true;
        }
        if (beside && wait) { Mark?.Invoke("wait", _promptBlock); JoinSide(); }
        Mark?.Invoke("waited", _promptBlock);
    }

    /// <summary>
    /// The part's kernels for this block are all launched. If the parts need most of a block's experts (three quarters), the rest of this block's start their way now for the parts still to come, and
    /// then the next block's, all of them: which ones it needs is known only after its routing. Only from page-locked memory. After the last part the block's experts may be evicted.
    /// </summary>
    public void EndPrompt()
    {
        if (_promptBlock < 0) throw new InvalidOperationException("no prompt block is open");
        PromptBatch(_openCount);
        int block = _promptBlock, next = block + 1 < Blocks ? block + 1 : _again ? 0 : -1;
        bool last = _part + 1 >= _partsHere;
        if (UploadBeside && _acc.DefaultStream is CudaStream && NeedsMost)
        {
            // joined at once: a later part would otherwise wait for the next block's experts too, which are sent behind these
            Mark?.Invoke("send", block);
            if (!last && SendRest(block)) { Mark?.Invoke("wait", block); JoinSide(); Mark?.Invoke("send", block); }
            if (next >= 0 && CanWalk(next)) SendRest(next);
            Mark?.Invoke("waited", block);
        }
        if (last) { _policy!.EndPrompt(); BlocksWalked++; }
        _promptBlock = -1;
    }

    // uploads what is missing of a block's experts, as far as there is place behind the walk
    private bool SendRest(int block)
    {
        if (_host[block].Lock == null) return false;
        Span<int> all = new int[Experts], chosen = new int[Experts], slots = new int[Experts];
        for (int e = 0; e < Experts; e++) all[e] = e;
        int n = _policy!.ReservePrompt(block, all, chosen, slots);
        SendReserved(block, chosen[..n], slots);
        return n > 0;
    }

    // uploads experts that ReservePrompt gave a slot, on the second stream
    private void SendReserved(int block, ReadOnlySpan<int> chosen, ReadOnlySpan<int> slots)
    {
        var h = _host[block]; int done = 0;
        try
        {
            for (; done < chosen.Length; done++)
            {
                Upload(_side!, h, chosen[done], slots[done], 0, h.ExpertBytes);
                _arriving.Add(slots[done]); _unasked.Add(slots[done]); SentAhead++;
            }
        }
        catch
        {
            for (int i = done; i < chosen.Length; i++) _policy!.Forget(block, chosen[i]);
            throw;
        }
    }

    // a step that an exception ended before JoinLastPart or EndPrompt: the policy counts its misses as resident, but they may not have been written
    private void AbandonOpenStep()
    {
        if (_promptBlock >= 0)
        {
            for (int i = _promptSent; i < _openCount; i++) if (_missed[i]) _policy!.Forget(_promptBlock, _openExperts[i]);
            _policy!.EndPrompt();
            _promptBlock = -1;
            if (_side != null) JoinSide();
        }
        if (_openBlock < 0) return;
        for (int i = 0; i < _openCount; i++) if (_missed[i]) _policy!.Forget(_openBlock, _openExperts[i]);
        _openBlock = -1;
        if (_side != null) JoinSide();                // uploads into the freed slots may still run
    }

    /// <summary>Expert <paramref name="expert"/>'s bytes of tensor <paramref name="tensorName"/> on the device, padded to whole 32-bit words (the kernels read words); throws when <see cref="EnsureResident"/> did not put it there.</summary>
    public ArrayView1D<byte, Stride1D.Dense> View(string tensorName, int expert)
        => PoolOf(tensorName).SubView(OffsetOf(tensorName, expert), (_parts[tensorName].Bytes + 3) & ~3L);

    /// <summary>All slots of the part this tensor's block uses: what a kernel binds that reads several experts, each at its <see cref="OffsetOf"/>.</summary>
    public ArrayView1D<byte, Stride1D.Dense> PoolOf(string tensorName) => (_pool ?? throw new InvalidOperationException("the store is not open"))[_partOf[_parts[tensorName].Block]].View;

    /// <summary>Bytes of one expert in this tensor.</summary>
    internal long BytesOf(string tensorName) => _parts[tensorName].Bytes;

    /// <summary>Where <see cref="View"/> begins in <see cref="PoolOf"/>, a multiple of 256; throws when the expert is not on the device.</summary>
    public long OffsetOf(string tensorName, int expert)
    {
        var part = _parts[tensorName];
        int slot = _policy?.SlotOf(part.Block, expert) ?? -1;
        if (slot < 0) throw new InvalidOperationException($"'{tensorName}': expert {expert} is not on the device (EnsureResident comes first)");
        int p = _partOf[part.Block];
        return (slot - _firstSlot[p]) * _poolParts[p].SlotBytes + part.Offset;
    }

    /// <summary>How often <see cref="BringPopularAsync"/> filled the pool, and how many experts were asked for since the last time (tests: what comes behind what).</summary>
    internal int PopularFills { get; private set; }
    internal long UsedSincePopular => Hits + Misses - _usesAtFill;
    private long _usesAtFill;

    /// <summary>How popular the model's experts are in general (<see cref="ExpertPopularity"/>), for <see cref="BringPopularAsync"/>; null when nobody has measured it.</summary>
    internal byte[]? Popularity { get; set; }

    /// <summary>How many uses just now the most popular expert of the list counts as, on top of what was really used.</summary>
    private const double PopularUses = 3;

    /// <summary>
    /// Fills the pool with the experts that are popular in general, the most popular first, until it holds the best it has room for or <paramref name="ct"/> says stop: for the time a user is reading or typing, behind the warm-up and the system text.
    /// What was used just before keeps its count, and the list counts on top of it (<see cref="PopularUses"/>). Until 12-28 it was forgotten: Lore measured 28 and 37 % MORE missing experts for two questions behind a system text of 600 tokens (Qwen4 UD-Q4_K_XL, 3,296 slots).
    /// The turn marks around every question need experts the warm-up had brought, and the block for drafts, which is not on the list, lost all of its own.
    /// SIMULATED (tools/qwen4exp-ref/list_behind_text_sim.py, 35 recorded answers, without the block for drafts), experts a question lacks without the list and with it: 3,295 slots 1,504 and 1,406 behind a system text, 1,436 and 1,302 without one; 5,520 slots
    /// 805 and 641, 1,119 and 539. The first 50 tokens lack 1 to 57 % fewer from 3,295 slots on, and as many as before, within 3 %, below. MEASURED by Lore on the card: Q4 (3,296 slots) 3 to 5 % fewer for the question, Q2 (more than half of the experts) 6 to 62 %. The store takes no other call meanwhile: cancel, and wait for the task. Returns how many experts it brought.
    /// </summary>
    internal async Task<int> BringPopularAsync(CancellationToken ct = default)
    {
        var policy = _policy ?? throw new InvalidOperationException("the store is not open"); ObjectDisposedException.ThrowIf(_disposed, this);
        if (Popularity == null || ct.IsCancellationRequested) return 0;
        AbandonOpenStep(); _unasked.Clear(); if (_arriving.Count > 0) JoinSide();
        var list = (byte[])Popularity.Clone(); for (int k = 0; k < list.Length; k++) if (_host[k / Experts].ExpertBytes == 0) list[k] = 0;       // this block's experts are not in the store
        PopularFills++; try { return await BringAsync(policy.StartFrom(list, PopularUses), ct).ConfigureAwait(false); } finally { _usesAtFill = Hits + Misses; }
    }

    private async Task<int> BringAsync((int Comes, int Leaves)[] plan, CancellationToken ct)
    {
        var policy = _policy!; int brought = 0; var expert = new int[1]; if (_slots.Length < 1) { _slots = new int[1]; _missed = new bool[1]; }
        foreach (var x in plan)
        {
            if (ct.IsCancellationRequested) break;
            int block = x.Comes / Experts, slot = policy.Exchange(x); expert[0] = x.Comes % Experts;
            if (_file != null) { _slots[0] = slot; _missed[0] = true; await ReadMissingAsync(block, expert, 0, 1).ConfigureAwait(false); }      // forgets it when it cannot be read
            else try { Upload(null, _host[block], expert[0], slot, 0, _host[block].ExpertBytes); } catch { policy.Forget(block, expert[0]); throw; }
            brought++;
        }
        return brought;
    }

    /// <summary>Whether this expert has a slot now.</summary>
    internal bool IsOnDevice(int block, int expert) => (_policy?.SlotOf(block, expert) ?? -1) >= 0;

    /// <summary>The experts that came to the device or left it since the last call, as block * <see cref="Experts"/> + expert (<see cref="ExpertRouting"/> keeps the device's table with it).</summary>
    internal int[] TakeMoved() => _policy?.TakeMoved() ?? Array.Empty<int>();

    /// <summary>Whether experts came or left since <see cref="TakeMoved"/>.</summary>
    internal bool HasMoved => _policy?.HasMoved ?? false;

    /// <summary>The model goes through <paramref name="tokens"/> tokens (1 for a decode step): the clock of the eviction policy.</summary>
    public void NextToken(int tokens = 1) { if (_roundStart < 0) _policy?.NextToken(tokens); }     // while parts take turns, BeginPart sets the clock

    /// <summary>Frees the pool and the host copies. As for every device buffer: await the accelerator's queued work first.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        // desktop: a queued upload still reads the host blocks released below (the browser backends take the bytes when the copy is called)
        if (_acc.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.WebGL or AcceleratorType.Wasm)) _acc.Synchronize();
        _side?.Synchronize(); _ring?.Dispose(); _ring = null; _side?.Dispose(); _side = null;
        if (_pool != null) foreach (var p in _pool) p.Dispose();
        _pool = null;
        foreach (var h in _host) { h.Lock?.Dispose(); h.Lock = null; h.Bytes = Array.Empty<byte>(); }
    }
}
