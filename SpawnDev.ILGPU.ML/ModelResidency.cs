using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML;

/// <summary>Something that knows how many bytes it holds on the device.</summary>
public interface IDeviceSized
{
    /// <summary>Bytes this object holds on the device NOW: its weights and the scratch it keeps between runs. Not a run's working set.</summary>
    long DeviceBytes { get; }
}

/// <summary>Why <see cref="ModelResidency"/> dropped a model.</summary>
public enum ModelEvictionReason
{
    /// <summary>Another model needed the room (least recently used first).</summary>
    MakeRoom,
    /// <summary>The app released its tag (<see cref="ModelResidency.ReleaseAsync"/>) or everything (<see cref="ModelResidency.ReleaseAllAsync"/>).</summary>
    Released,
    /// <summary><see cref="ModelResidency.TrimAsync"/> brought the models back under the budget.</summary>
    Trimmed,
}

/// <summary>One dropped model: its key, the bytes it held, why, and (for <see cref="ModelEvictionReason.MakeRoom"/>) the key it made room for.</summary>
public readonly record struct ModelEviction(string Key, long Bytes, ModelEvictionReason Reason, string? ForKey);

/// <summary>What <see cref="ModelResidency.CanFit"/> found for a model of a given size.</summary>
/// <param name="Fits">It fits, counting idle kept models that would be dropped for it.</param>
/// <param name="FitsWithoutDropping">It fits in what is free plus idle pool scratch, without dropping a model.</param>
/// <param name="FreeBytes">Free bytes as the device answers within the budget (-1: the device cannot say and no budget is set).</param>
/// <param name="ReclaimableBytes">Idle pool scratch the device could give back first.</param>
/// <param name="DroppableBytes">Bytes held by idle kept models (no lease) that would be dropped, least recently used first.</param>
public readonly record struct ModelFit(bool Fits, bool FitsWithoutDropping, long FreeBytes, long ReclaimableBytes, long DroppableBytes);

/// <summary>A kept model: its key, the bytes it holds, how many leases it has, and when it was last acquired (<see cref="System.Diagnostics.Stopwatch.GetTimestamp"/>).</summary>
public readonly record struct ResidentModel(string Key, long Bytes, int Leases, long LastUsedTimestamp);

/// <summary>Load times of one kind (<see cref="ModelResidency.AcquireAsync{T}(string, Func{Task{T}}, long, string?, string)"/> loadKind: "cache", "download", or "" when not given).</summary>
/// <param name="LastSeconds">The most recent load of this kind.</param>
/// <param name="BestSeconds">The fastest load of this kind this session (a seeded figure counts until the first real load of its kind replaces it).</param>
/// <param name="Loads">Real loads of this kind this session (seeded figures are not counted).</param>
public readonly record struct ModelLoadTimes(double LastSeconds, double BestSeconds, int Loads);

/// <summary>
/// What <see cref="ModelResidency"/> measured for one model key (SpawnGen / SpawnDev.Hive: a host advertises real figures, not file sizes). -1 = not measured.
/// </summary>
/// <param name="Key">The model key.</param>
/// <param name="DeviceBytes">What it holds on the device once loaded (the largest measured; <see cref="ModelResidency.KnownSizes"/>).</param>
/// <param name="LastLoadSeconds">The most recent load, any kind: the load delegate's wall time (graph build + weight upload; not the first run's kernel compiles).</param>
/// <param name="BestLoadSeconds">The fastest load, any kind.</param>
/// <param name="Loads">Real loads this session.</param>
/// <param name="Resident">On the device now.</param>
/// <param name="FirstRunSeconds">The first lease after a load, acquire to end (or what <see cref="ModelLease{T}.ReportRun"/> said): on WebGPU this is where pipeline creation lands, a
/// cost charged once per load, not per run.</param>
/// <param name="PeakRunBytes">How much the device's allocation grew over that first lease (the pools keep a run's scratch, so this is the run's working set: activations, a VAE decode at
/// that size). Only measured when nothing else loaded or ran meanwhile; for a lazy model it includes the weights it loaded inside the lease.</param>
/// <param name="LoadSecondsByKind">Load times per loadKind ("cache", "download", "").</param>
public readonly record struct ModelStats(string Key, long DeviceBytes, double LastLoadSeconds, double BestLoadSeconds, int Loads, bool Resident, double FirstRunSeconds,
    long PeakRunBytes, IReadOnlyDictionary<string, ModelLoadTimes> LoadSecondsByKind);

/// <summary>
/// What <see cref="ModelResidency.CanFit(long, Func{string, bool})"/> found when only the models a planner allows may go (SpawnDev.Hive: the planner decides which models a peer drops).
/// </summary>
/// <param name="Fits">It fits after dropping <see cref="Drops"/> (free memory and idle pool scratch first).</param>
/// <param name="Drops">The allowed idle models that would be dropped, least recently used first; only as many as needed.</param>
/// <param name="Needs">When it does not fit: the other idle models that would ALSO have to go, least recently used first, as many as cover <see cref="ShortBytes"/> (fewer when even all of
/// them would not; leased models never go and are not listed).</param>
/// <param name="ShortBytes">Bytes still missing after every allowed drop (0 when it fits).</param>
/// <param name="FreeBytes">Free bytes as the device answers within the budget (-1: the device cannot say and no budget is set: nothing limits, it fits).</param>
/// <param name="ReclaimableBytes">Idle pool scratch the device could give back first.</param>
public readonly record struct ModelDropPlan(bool Fits, IReadOnlyList<ResidentModel> Drops, IReadOnlyList<ResidentModel> Needs, long ShortBytes, long FreeBytes, long ReclaimableBytes);

/// <summary>
/// Thrown by <see cref="ModelResidency.AcquireAsync{T}(string, Func{Task{T}}, long, string?, Func{string, bool})"/> when the model does not fit after dropping every idle model the planner
/// allows: nothing was added and nothing was dropped (unless sizes were misjudged: then the planned drops happened and it was still short). <see cref="Needs"/> lists what else would have to go.
/// </summary>
public sealed class ModelRoomException(string key, long shortBytes, IReadOnlyList<ResidentModel> needs)
    : InvalidOperationException($"'{key}' does not fit: {shortBytes >> 20} MB short after the allowed drops" +
        (needs.Count > 0 ? $"; would also need to drop {string.Join(", ", needs.Select(n => $"'{n.Key}' ({n.Bytes >> 20} MB)"))}." : "."))
{
    /// <summary>The model that was asked for.</summary>
    public string Key { get; } = key;
    /// <summary>Bytes still missing after every allowed drop.</summary>
    public long ShortBytes { get; } = shortBytes;
    /// <summary>The other idle models that would also have to go, least recently used first.</summary>
    public IReadOnlyList<ResidentModel> Needs { get; } = needs;
}

/// <summary>
/// Keeps models on the device while there is room and drops the least recently used idle one when the next would not fit. One per accelerator, owned by the application.
/// <para>
/// A model is used through a lease (<see cref="AcquireAsync"/>): while any lease on it is alive it is never dropped. Dropping happens only inside an awaited call of this class, after the
/// device is drained, so no queued browser work reads freed weights; using the model again loads it again through its <c>load</c> delegate, and nothing in the model classes changes.
/// </para>
/// <para>
/// Design and the measurements behind it: _DevComms/2026-11-25-tuvok-DESIGN-ml-model-residency.md (GpuResidency in SpawnDev.AI.Server, which this generalizes: evicting everything cost 130 s of
/// re-uploads on a card with 10.6 GB free; evicting nothing froze a 12 GB card at 96 %).
/// </para>
/// </summary>
public sealed class ModelResidency : IAsyncDisposable
{
    /// <summary>What the manager needs from the device (a fake in tests).</summary>
    internal interface IDevice
    {
        /// <summary>The device's free bytes, when the backend can say (see <see cref="Accelerator.TryGetFreeMemory"/>).</summary>
        bool TryGetFree(out long free);
        /// <summary>Gives back idle scratch (buffer pools), at least <paramref name="bytes"/> when they hold that much; returns the bytes freed.</summary>
        long ReclaimIdle(long bytes);
        /// <summary>Waits until no queued work can touch memory about to be freed.</summary>
        Task DrainAsync();
        /// <summary>Sets the device's own budget (ILGPU <c>Accelerator.DeviceMemoryBudgetBytes</c>), so its free-memory answer and its idle-scratch reclaim use the same number.</summary>
        void SetBudget(long? bytes);
        /// <summary>Everything allocated on the device now (ILGPU <c>Accelerator.AllocatedDeviceBytes</c>): models, pools, caches.</summary>
        long AllocatedBytes { get; }
        /// <summary>
        /// What is allocated and NOT idle scratch the pools could give back (AllocatedDeviceBytes - ReclaimableDeviceBytes, ILGPU 5.4.51): what models and work in flight hold.
        /// A model that does not report its size is measured by the growth of this, so a run's idle scratch is not counted as the model (Lore, RX 590, 2026-11-26: measured
        /// by allocation growth, 7.3 GB of kept models with 4.9 GB allocated).
        /// </summary>
        long HeldBytes { get; }
    }

    private sealed class AcceleratorDevice(Accelerator accelerator) : IDevice
    {
        public bool TryGetFree(out long free) => accelerator.TryGetFreeMemory(out free);
        public long ReclaimIdle(long bytes) => accelerator.ReclaimDeviceMemory(bytes);
        public Task DrainAsync() => accelerator.SynchronizeAsync();
        public void SetBudget(long? bytes) => accelerator.DeviceMemoryBudgetBytes = bytes;
        public long AllocatedBytes => accelerator.AllocatedDeviceBytes;
        public long HeldBytes => accelerator.AllocatedDeviceBytes - accelerator.ReclaimableDeviceBytes();
    }

    private sealed class Entry(string key)
    {
        public readonly string Key = key;
        public readonly HashSet<string> Tags = new(StringComparer.Ordinal);
        public readonly TaskCompletionSource Ready = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public IDisposable? Model;          // null while it loads
        public int Leases;
        public long Bytes;                  // measured after the load
        public long Reserved;               // counted while it loads
        public long LastUsed = System.Diagnostics.Stopwatch.GetTimestamp();
        public int Generation;
        public bool DropWhenIdle;           // released while leased: dropped when the last lease ends
        public long LazyFrom = -1;          // a model that is not IDeviceSized: device bytes held when its lease asked for room (EnsureRoomAsync), measured again when the lease ends
        public long LazyStartsAt;           // _growthStarts when that window opened (its own start included)
        public bool LazyAlone;              // nothing else that grows the device (a load, another lazy window) was open when it opened
    }

    // Measuring by growth (held after - held before) is only true when nothing else grew the device in the window. Loads and lazy windows (EnsureRoomAsync -> lease end,
    // or -> the next growth start) share one rule. A growth start (a load, a lazy window opening) ENDS every lazy window open then: one that opened alone and saw no other
    // start measures what the device gained since; in a prompt that runs its models one after another that is the model's own first run, though its lease stays open
    // until the prompt ends. Before, the window ran to the lease's end and took in what loaded meanwhile (Lore, RX 590, "Speak and listen": Kokoro remembered at 2.56 GB
    // = Kokoro + Parakeet's load; the largest size seen is the one remembered). A window or load that begins while a load is running is not measured.
    private int _loadsRunning;
    private long _growthStarts;

    /// <summary>A growth begins: ends the lazy windows open now (see above) and returns its start number. Call before counting the caller's own load as running.</summary>
    private long StartGrowth(Entry? self)
    {
        long held = _device.HeldBytes;                                   // no lock held: the pools take their own
        List<string>? notes = null;
        long start;
        lock (_sync)
        {
            long current = Interlocked.Read(ref _growthStarts);
            foreach (var e in _entries.Values)
            {
                if (ReferenceEquals(e, self) || e.LazyFrom < 0) continue;
                if (e.LazyAlone && current == e.LazyStartsAt && Volatile.Read(ref _loadsRunning) == 0)
                {
                    if (held - e.LazyFrom > 0)
                    {
                        e.Bytes = held - e.LazyFrom;
                        if (e.Bytes > _knownBytes.GetValueOrDefault(e.Key)) _knownBytes[e.Key] = e.Bytes;
                    }
                }
                else (notes ??= new()).Add($"[ModelResidency] '{e.Key}': not measured (another load ran in its window); keeps {e.Bytes / (1024 * 1024)} MB");
                e.LazyFrom = -1;
            }
            start = Interlocked.Increment(ref _growthStarts);
        }
        if (notes != null) foreach (var n in notes) Log?.Invoke(n);
        return start;
    }

    private sealed class Holder(string key, Func<bool> isResident, Func<long> bytes, Func<Task<bool>> evict)
    {
        public readonly string Key = key;
        public readonly Func<bool> IsResident = isResident;
        public readonly Func<long> Bytes = bytes;
        public readonly Func<Task<bool>> Evict = evict;
        public long LastUsed = System.Diagnostics.Stopwatch.GetTimestamp();     // never "never": a holder registered and not yet touched must not look like the oldest
    }

    private readonly IDevice _device;
    private readonly object _sync = new();                  // the tables and counters: never held across an await
    private readonly SemaphoreSlim _room = new(1, 1);       // one make-room / drop at a time
    private readonly Dictionary<string, Entry> _entries = new(StringComparer.Ordinal);
    private readonly Dictionary<string, Holder> _holders = new(StringComparer.Ordinal);
    private readonly Dictionary<string, long> _knownBytes = new(StringComparer.Ordinal);
    private int _generation;
    private bool _disposed, _warnedNoBudget;

    /// <summary>A manager for <paramref name="accelerator"/>, which stays the application's (never disposed here).</summary>
    public ModelResidency(Accelerator accelerator) : this(new AcceleratorDevice(accelerator ?? throw new ArgumentNullException(nameof(accelerator)))) { }

    internal ModelResidency(IDevice device) => _device = device;

    /// <summary>
    /// The most bytes the kept models may hold; null (the default) = no limit of the app's. Where the backend reports free memory, that limits too. With neither, nothing is ever dropped to make
    /// room (today's behaviour) and <see cref="Log"/> says once what to set. In a browser it must come from the app: a page gets no memory figure.
    /// Lowering it takes effect at the next <see cref="AcquireAsync"/> or at <see cref="TrimAsync"/>.
    /// </summary>
    public long? BudgetBytes
    {
        get => _budget;
        set
        {
            if (value < 0) throw new ArgumentOutOfRangeException(nameof(value));
            _budget = value;
            _device.SetBudget(value);
        }
    }
    private long? _budget;

    /// <summary>
    /// What a load with no size (no expectedBytes, never loaded before) is assumed to need when <see cref="BudgetBytes"/> is set. Null (the default) = the largest model this manager has
    /// measured; when it has measured none, every idle model is dropped before the load (on a small card the load itself is what over-allocates). An app that knows its models' range can set it
    /// (Lore, 2026-11-25: dropping everything for each first load emptied a 1 TB budget).
    /// </summary>
    public long? UnknownSizeBytes
    {
        get => _unknownSize;
        set { if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value)); _unknownSize = value; }
    }
    private long? _unknownSize;

    /// <summary>Bytes kept free beyond a model's own, for a run's working set (default 0).</summary>
    public long ReserveBytes { get; set; }

    /// <summary>Raised after a model was dropped.</summary>
    public event Action<ModelEviction>? Evicted;

    /// <summary>One line per decision worth explaining later (a drop, a model loaded over the budget, an undisposed lease). Null for quiet.</summary>
    public Action<string>? Log { get; set; }

    /// <summary>
    /// Would a model of <paramref name="bytes"/> fit, before anything is loaded (a planner choosing which models a device should hold: SpawnDev.Hive)? Free memory
    /// comes from the device (budget-aware, as <see cref="AcquireAsync"/> sees it), plus idle pool scratch it could give back; <see cref="ModelFit.Fits"/>
    /// also counts the idle kept models that would be dropped for it (leased ones never are). <see cref="ReserveBytes"/> is kept free on top. A device
    /// that cannot say how much is free, with no <see cref="BudgetBytes"/>, answers Fits with <see cref="ModelFit.FreeBytes"/> = -1 (nothing limits it).
    /// </summary>
    public ModelFit CanFit(long bytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(bytes);
        if (!TryFree(0, out long free)) return new ModelFit(true, true, -1, 0, 0);
        long reclaimable = Math.Max(0, _device.AllocatedBytes - _device.HeldBytes);
        long droppable;
        lock (_sync) droppable = _entries.Values.Where(e => e.Model != null && e.Leases == 0 && !e.DropWhenIdle).Sum(e => e.Bytes);
        long need = bytes + ReserveBytes;
        return new ModelFit(free + reclaimable + droppable >= need, free + reclaimable >= need, free, reclaimable, droppable);
    }

    /// <summary>
    /// <see cref="CanFit(long)"/> when only the idle models <paramref name="mayDrop"/> accepts may be dropped: which ones would go, and if that is not enough, how short it is and which other
    /// models would also have to go. The same plan <see cref="AcquireAsync{T}(string, Func{Task{T}}, long, string?, Func{string, bool})"/> follows. Registered engines (<see cref="Register"/>) are
    /// candidates too, by their key.
    /// </summary>
    public ModelDropPlan CanFit(long bytes, Func<string, bool> mayDrop)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(bytes);
        ArgumentNullException.ThrowIfNull(mayDrop);
        if (!TryFree(0, out long free)) return new ModelDropPlan(true, Array.Empty<ResidentModel>(), Array.Empty<ResidentModel>(), 0, -1, 0);
        long reclaimable = Math.Max(0, _device.AllocatedBytes - _device.HeldBytes);
        var (drops, needs, shortBytes) = PlanDrops(bytes + ReserveBytes, free + reclaimable, mayDrop, null);
        return new ModelDropPlan(shortBytes <= 0, drops.Select(d => d.Model).ToList(), needs, Math.Max(0, shortBytes), free, reclaimable);
    }

    private readonly record struct DropCandidate(ResidentModel Model, Entry? Entry, Holder? Holder);

    // the planner's drops: allowed idle models (and resident registered engines), least recently used first, until `available` covers `need`; then, when still short, the other idle
    // ones that would also have to go. Leased models are never candidates.
    private (List<DropCandidate> Drops, List<ResidentModel> Needs, long Short) PlanDrops(long need, long available, Func<string, bool> mayDrop, string? forKey)
    {
        Holder[] holders;
        List<DropCandidate> candidates;
        lock (_sync)
        {
            candidates = _entries.Values.Where(e => e.Model != null && e.Leases == 0 && e.Key != forKey)
                .Select(e => new DropCandidate(new ResidentModel(e.Key, e.Bytes, 0, e.LastUsed), e, null)).ToList();
            holders = _holders.Values.Where(h => h.Key != forKey).ToArray();
        }
        foreach (var h in holders)                                              // app code: never under the lock
            if (h.IsResident()) candidates.Add(new DropCandidate(new ResidentModel(h.Key, h.Bytes(), 0, h.LastUsed), null, h));
        candidates.Sort((a, b) => a.Model.LastUsedTimestamp.CompareTo(b.Model.LastUsedTimestamp));
        var drops = new List<DropCandidate>();
        foreach (var c in candidates)
        {
            if (available >= need) break;
            if (!mayDrop(c.Model.Key)) continue;
            drops.Add(c);
            available += c.Model.Bytes;
        }
        long shortBytes = need - available;
        var needs = new List<ResidentModel>();
        if (shortBytes > 0)
        {
            long covered = 0;
            foreach (var c in candidates)
            {
                if (covered >= shortBytes) break;
                if (mayDrop(c.Model.Key)) continue;
                needs.Add(c.Model);
                covered += c.Model.Bytes;
            }
        }
        return (drops, needs, shortBytes);
    }

    /// <summary>The models on the device now, least recently used first.</summary>
    public IReadOnlyList<ResidentModel> Resident
    {
        get
        {
            lock (_sync)
                return _entries.Values.Where(e => e.Model != null).OrderBy(e => e.LastUsed).Select(e => new ResidentModel(e.Key, e.Bytes, e.Leases, e.LastUsed)).ToList();
        }
    }

    /// <summary>
    /// The model for <paramref name="key"/>: the kept one, or a new one from <paramref name="load"/> after making room for it. Dispose the lease (<c>await using</c>) when the run that uses the model ended.
    /// </summary>
    /// <param name="key">What identifies the model (a file, a pipeline): the same key is the same model.</param>
    /// <param name="load">Loads it. One load per key at a time; a failure throws in every waiting caller and leaves nothing behind.</param>
    /// <param name="expectedBytes">What it will hold on the device (0 = the size measured the last time, if any). With a budget and no size, room is made for <see cref="UnknownSizeBytes"/>.</param>
    /// <param name="tag">Whose it is (a tab, a workflow): <see cref="ReleaseAsync"/> drops it.</param>
    public Task<ModelLease<T>> AcquireAsync<T>(string key, Func<Task<T>> load, long expectedBytes = 0, string? tag = null) where T : class, IDisposable
        => AcquireCoreAsync(key, load, expectedBytes, tag, null, null);

    /// <summary>
    /// <see cref="AcquireAsync{T}(string, Func{Task{T}}, long, string?)"/> where a planner decides what may go (SpawnDev.Hive): room is made by dropping ONLY idle models whose key
    /// <paramref name="mayDrop"/> accepts, least recently used first (the plan <see cref="CanFit(long, Func{string, bool})"/> reports). When that cannot free enough it throws
    /// <see cref="ModelRoomException"/> (what else would have to go, and how short) having added nothing and dropped nothing: this path never loads over the budget. A model already
    /// resident is simply leased. With no free-memory figure and no <see cref="BudgetBytes"/> nothing limits, as with the other overload.
    /// </summary>
    /// <param name="mayDrop">Which kept models (and registered engines), by key, this load may drop.</param>
    public Task<ModelLease<T>> AcquireAsync<T>(string key, Func<Task<T>> load, long expectedBytes, string? tag, Func<string, bool> mayDrop) where T : class, IDisposable
    {
        ArgumentNullException.ThrowIfNull(mayDrop);
        return AcquireCoreAsync(key, load, expectedBytes, tag, mayDrop, null);
    }

    /// <summary>
    /// <see cref="AcquireAsync{T}(string, Func{Task{T}}, long, string?)"/> naming where a load will come from (<paramref name="loadKind"/>: "cache" = OPFS / disk, "download" = the network,
    /// or anything the app uses): the load's seconds are kept per kind in <see cref="Known"/> (a planner's "cached = load time, neither = download time").
    /// </summary>
    public Task<ModelLease<T>> AcquireAsync<T>(string key, Func<Task<T>> load, long expectedBytes, string? tag, string loadKind) where T : class, IDisposable
        => AcquireCoreAsync(key, load, expectedBytes, tag, null, loadKind);

    /// <summary>The planner's <see cref="AcquireAsync{T}(string, Func{Task{T}}, long, string?, Func{string, bool})"/> with a <paramref name="loadKind"/> for <see cref="Known"/>.</summary>
    public Task<ModelLease<T>> AcquireAsync<T>(string key, Func<Task<T>> load, long expectedBytes, string? tag, Func<string, bool> mayDrop, string loadKind) where T : class, IDisposable
    {
        ArgumentNullException.ThrowIfNull(mayDrop);
        return AcquireCoreAsync(key, load, expectedBytes, tag, mayDrop, loadKind);
    }

    private async Task<ModelLease<T>> AcquireCoreAsync<T>(string key, Func<Task<T>> load, long expectedBytes, string? tag, Func<string, bool>? mayDrop, string? loadKind) where T : class, IDisposable
    {
        ArgumentException.ThrowIfNullOrEmpty(key);
        ArgumentNullException.ThrowIfNull(load);
        ArgumentOutOfRangeException.ThrowIfNegative(expectedBytes);
        Entry entry;
        bool owner = false;
        RunProbe? probe = null;
        await _room.WaitAsync().ConfigureAwait(false);
        try
        {
            lock (_sync)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                if (_entries.TryGetValue(key, out var existing))
                {
                    entry = existing;
                }
                else
                {
                    long want = expectedBytes > 0 ? expectedBytes : _knownBytes.GetValueOrDefault(key);
                    entry = new Entry(key) { Reserved = want, Generation = _generation };
                    _entries[key] = entry;
                    owner = true;
                }
                entry.Leases++;
                Interlocked.Increment(ref _leaseSerial);
                entry.LastUsed = System.Diagnostics.Stopwatch.GetTimestamp();
                entry.DropWhenIdle = false;
                if (tag != null) entry.Tags.Add(tag);
            }
            if (owner)
            {
                try
                {
                    if (mayDrop != null) await MakeRoomPlannedAsync(entry.Reserved, key, mayDrop).ConfigureAwait(false);
                    else await MakeRoomAsync(entry.Reserved, key).ConfigureAwait(false);
                }
                catch (Exception ex) { Fail(entry, ex); throw; }
            }
        }
        finally { _room.Release(); }

        if (!owner)
        {
            await entry.Ready.Task.ConfigureAwait(false);       // a failed load throws here too
        }
        else
        {
            T model;
            long heldBefore = _device.HeldBytes;
            long startsAt = StartGrowth(null);
            bool alone = Interlocked.Increment(ref _loadsRunning) == 1;
            long loadStart = System.Diagnostics.Stopwatch.GetTimestamp();
            try { model = await load().ConfigureAwait(false) ?? throw new InvalidOperationException($"The load of '{key}' returned no model."); }
            catch (Exception ex) { Fail(entry, ex); throw; }
            finally { Interlocked.Decrement(ref _loadsRunning); }
            alone &= Interlocked.Read(ref _growthStarts) == startsAt;        // no other load or lazy window started while this one ran
            bool lost, closed;
            long measured = -1;
            if (model is IDeviceSized sized)
            {
                try { measured = sized.DeviceBytes; }                               // app code: never under the lock
                catch (Exception ex) { Log?.Invoke($"[ModelResidency] '{key}'.DeviceBytes threw {ex.GetType().Name}: {ex.Message}"); }
            }
            else if (alone)
                // a model that does not report its size: what the device holds more after its load than before (held = allocated - idle scratch the pools could give back, so
                // scratch is not counted). Errs high when other work took memory meanwhile (a running prompt); a load that overlapped another load is not measured at all
                measured = Math.Max(0, _device.HeldBytes - heldBefore);
            lock (_sync)
            {
                lost = entry.Generation != _generation;         // the device went away while it loaded
                closed = _disposed;
                if (!lost && !closed)
                {
                    entry.Model = model;
                    // a lazy model holds nothing yet (0): its weights load inside the lease and are measured when it ends; until then the size it was loaded for counts
                    entry.Bytes = measured > 0 ? measured : entry.Reserved;
                    entry.Reserved = 0;
                    if (entry.Bytes > _knownBytes.GetValueOrDefault(key)) _knownBytes[key] = entry.Bytes;
                }
            }
            if (lost || closed)
            {
                var ex = lost ? new InvalidOperationException($"The device was lost while '{key}' loaded.") : (Exception)new ObjectDisposedException(nameof(ModelResidency));
                if (closed && !lost) model.Dispose();           // a lost device's memory is gone: freeing into it is what must not happen
                Fail(entry, ex);
                throw ex;
            }
            entry.Ready.TrySetResult();
            var loaded = RecordLoad(key, (System.Diagnostics.Stopwatch.GetTimestamp() - loadStart) / (double)System.Diagnostics.Stopwatch.Frequency, loadKind);
            Loaded?.Invoke(loaded);
            probe = NewProbe(entry);
        }
        if (entry.Model is not T typed)
        {
            string actual = entry.Model?.GetType().Name ?? "nothing";
            Release(entry);
            throw new InvalidOperationException($"'{key}' holds a {actual}, not a {typeof(T).Name}: one key is one model.");
        }
        return new ModelLease<T>(this, entry, typed, key, probe);
    }

    /// <summary>
    /// A lease on <paramref name="key"/> only if that model is on the device now: never loads, never makes room, never drops another model. Null when it is not resident, is still loading,
    /// is a different type, or is draining (released while leased: <see cref="ReleaseAsync"/> drops it when its last lease ends, and a drain hands out no new leases). For a host that serves
    /// only the models assigned to it and refuses the rest (SpawnDev.Hive: a request for a model the peer does not hold answers 409 instead of swapping one in).
    /// </summary>
    /// <param name="key">The key the model was acquired under.</param>
    /// <param name="tag">Whose the lease is, as for <see cref="AcquireAsync"/>.</param>
    public ModelLease<T>? TryAcquireResident<T>(string key, string? tag = null) where T : class, IDisposable
    {
        ArgumentException.ThrowIfNullOrEmpty(key);
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_entries.TryGetValue(key, out var entry) || entry.Model is not T typed || entry.DropWhenIdle || entry.Generation != _generation)
                return null;
            entry.Leases++;
            Interlocked.Increment(ref _leaseSerial);
            entry.LastUsed = System.Diagnostics.Stopwatch.GetTimestamp();
            if (tag != null) entry.Tags.Add(tag);
            return new ModelLease<T>(this, entry, typed, key);
        }
    }

    /// <summary>
    /// Joins an engine that loads and unloads its own model: counted in the budget while <paramref name="isResident"/>, and asked to unload (<paramref name="evict"/>, false = refused, e.g. it is in use)
    /// when room is needed, in least-recently-used order with the leased models. Call <see cref="EnsureRoomForAsync"/> before it loads and <see cref="Touch"/> when it is used.
    /// </summary>
    public void Register(string key, Func<bool> isResident, Func<long> bytes, Func<Task<bool>> evict)
    {
        ArgumentException.ThrowIfNullOrEmpty(key);
        ArgumentNullException.ThrowIfNull(isResident); ArgumentNullException.ThrowIfNull(bytes); ArgumentNullException.ThrowIfNull(evict);
        lock (_sync) _holders[key] = new Holder(key, isResident, bytes, evict);
    }

    /// <summary>Removes a holder joined with <see cref="Register"/>.</summary>
    public void Unregister(string key) { lock (_sync) _holders.Remove(key); }

    /// <summary>Notes that a registered holder was just used.</summary>
    public void Touch(string key) { lock (_sync) if (_holders.TryGetValue(key, out var h)) h.LastUsed = System.Diagnostics.Stopwatch.GetTimestamp(); }

    /// <summary>Makes room for a registered holder that is about to load (a no-op when it is resident already).</summary>
    public Task EnsureRoomForAsync(string key) => EnsureRoomForAsync(key, 0);

    /// <summary>
    /// The same for a run that needs more than usual, such as one with pictures on the device: room for <paramref name="extraBytes"/> beside a holder that is resident, and for its size and <paramref name="extraBytes"/> when it is not.
    /// The holder itself is never dropped. Idle scratch goes first, also what the holder's own last run left in the pools.
    /// </summary>
    public async Task EnsureRoomForAsync(string key, long extraBytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(extraBytes);
        Holder? h;
        lock (_sync) { _holders.TryGetValue(key, out h); if (h != null) h.LastUsed = System.Diagnostics.Stopwatch.GetTimestamp(); }
        if (h == null) throw new ArgumentException($"No holder '{key}' is registered.", nameof(key));
        await _room.WaitAsync().ConfigureAwait(false);
        try
        {
            long own = h.IsResident() ? 0 : h.Bytes();
            if (own > 0 || extraBytes > 0) await MakeRoomAsync(Math.Max(0, own) + extraBytes, key).ConfigureAwait(false);
            else if (!h.IsResident()) await MakeRoomAsync(own, key).ConfigureAwait(false);      // no known size: MakeRoomAsync takes a guess
        }
        finally { _room.Release(); }
    }

    /// <summary>
    /// Drops the idle models of <paramref name="tag"/> that no other tag holds (a closed tab). One in use is dropped when its last lease ends. Returns how many were dropped now.
    /// </summary>
    public async Task<int> ReleaseAsync(string tag)
    {
        ArgumentNullException.ThrowIfNull(tag);
        return await DropAsync(e => e.Tags.Remove(tag) && e.Tags.Count == 0, ModelEvictionReason.Released).ConfigureAwait(false);
    }

    /// <summary>For a sync Dispose (a pipeline's): <see cref="ReleaseAsync"/> started and not awaited. It still drains the device before it frees anything; a failure goes to <see cref="Log"/>.</summary>
    internal void ReleaseLater(string tag) => _ = ReleaseLaterAsync(tag);

    private async Task ReleaseLaterAsync(string tag)
    {
        try { await ReleaseAsync(tag).ConfigureAwait(false); }
        catch (Exception ex) { Log?.Invoke($"[ModelResidency] releasing '{tag}' failed: {ex.Message}"); }
    }

    /// <summary>Unique tags for pipelines that lease from a manager (each releases its own on Dispose).</summary>
    internal static string NewTag(string owner) => $"{owner}#{Interlocked.Increment(ref s_tags)}";
    private static int s_tags;

    /// <summary>Drops every idle model; one in use when its last lease ends. Returns how many were dropped now.</summary>
    public Task<int> ReleaseAllAsync() => DropAsync(_ => true, ModelEvictionReason.Released);

    /// <summary>Gives back idle pool scratch first, then drops idle models, least recently used first, until <see cref="ReserveBytes"/> is free within <see cref="BudgetBytes"/>
    /// (after it was lowered), as the accelerator counts it. Returns how many models were dropped.</summary>
    /// <remarks>
    /// Zero free counts as at or over the budget, even with no <see cref="ReserveBytes"/>: the accelerator clamps its answer at 0 (ILGPU: max(0, budget - allocated);
    /// CUDA also caps it by the driver's free), so a device far over a lowered budget reports exactly 0, and "trim while free &lt; 0" dropped nothing (Data, Hive M1
    /// 2026-11-29: budget 343 MB, 2,874 MB allocated, an idle 2,187 MB model kept).
    /// </remarks>
    public async Task<int> TrimAsync()
    {
        await _room.WaitAsync().ConfigureAwait(false);
        try
        {
            bool Over() => BudgetBytes != null && TryFree(0, out long free) && free < Math.Max(ReserveBytes, 1);
            // idle pool scratch first, as a load's MakeRoom does (Data, Hive SetBudget 2026-11-30: a budget that fits the models but not models + idle scratch dropped a
            // model it did not need to). How far over: what is allocated beyond the budget, plus the reserve.
            if (Over() && BudgetBytes is long budget)
                _device.ReclaimIdle(Math.Max(1, _device.AllocatedBytes - budget + ReserveBytes));
            return await EvictUntilAsync(Over, ModelEvictionReason.Trimmed, null).ConfigureAwait(false);
        }
        finally { _room.Release(); }
    }

    /// <summary>
    /// The device is gone (a lost WebGPU device): forget every model WITHOUT disposing it. A load that is still running throws in its callers when it ends. The manager can be used again with models
    /// loaded on the new device only if that is the same accelerator; a new accelerator needs a new manager.
    /// </summary>
    public void Invalidate()
    {
        lock (_sync)
        {
            _generation++;
            _entries.Clear();
        }
    }

    /// <summary>Drops every idle model and refuses new ones. A model still leased is dropped by its last lease.</summary>
    public async ValueTask DisposeAsync()
    {
        lock (_sync)
        {
            if (_disposed) return;
            _disposed = true;
        }
        await ReleaseAllAsync().ConfigureAwait(false);
    }

    // ------------------------------------------------------------------------------------------------------------------------ leases

    private void Release(Entry entry)
    {
        lock (_sync) entry.Leases--;
    }

    // a model's size now (a lazy model's weights load inside its lease): the entry holds the current size, the remembered size per key the largest seen
    private void Remeasure(Entry entry)
    {
        long now;
        if (entry.Model is not IDeviceSized sized)
        {
            // not sized: a lazy load inside the lease is what the device holds more now than at its EnsureRoomAsync (held: idle scratch the run left in the pools is not counted)
            long from; bool alone;
            lock (_sync)
            {
                from = entry.LazyFrom; entry.LazyFrom = -1;
                alone = entry.LazyAlone && Interlocked.Read(ref _growthStarts) == entry.LazyStartsAt && Volatile.Read(ref _loadsRunning) == 0;
            }
            if (from < 0) return;
            if (!alone)
            {
                Log?.Invoke($"[ModelResidency] '{entry.Key}': not measured (another load ran in its window); keeps {entry.Bytes / (1024 * 1024)} MB");
                return;
            }
            now = _device.HeldBytes - from is > 0 and var grew ? grew : entry.Bytes;
        }
        else
        {
            try { now = sized.DeviceBytes; }                                  // app code: never under the lock
            catch (Exception ex) { Log?.Invoke($"[ModelResidency] '{entry.Key}'.DeviceBytes threw {ex.GetType().Name}: {ex.Message}"); return; }
        }
        lock (_sync)
        {
            entry.Bytes = now;
            if (now > _knownBytes.GetValueOrDefault(entry.Key)) _knownBytes[entry.Key] = now;
        }
    }

    internal async Task EnsureRoomForLeaseAsync(object entryObject, long bytes)
    {
        var entry = (Entry)entryObject;
        await _room.WaitAsync().ConfigureAwait(false);
        try
        {
            if (bytes == 0)
            {
                long known, holds;
                lock (_sync) { known = _knownBytes.GetValueOrDefault(entry.Key); holds = entry.Bytes; }
                bytes = known > 0 ? Math.Max(0, known - holds) : 0;        // known: only what is still missing; never measured: 0 = the unknown-size rule
                if (known > 0 && bytes == 0) bytes = -1;                     // it holds all it was measured at: no room to make
            }
            if (bytes >= 0) await MakeRoomAsync(bytes, entry.Key).ConfigureAwait(false);
            if (entry.Model is not IDeviceSized)
            {
                bool open;
                lock (_sync) open = entry.LazyFrom >= 0;
                if (!open)
                {
                    long start = StartGrowth(entry);                       // ends the windows of the models before it
                    long now = _device.HeldBytes;
                    lock (_sync)
                        if (entry.LazyFrom < 0)
                        {
                            entry.LazyFrom = now;
                            entry.LazyAlone = Volatile.Read(ref _loadsRunning) == 0;
                            entry.LazyStartsAt = start;
                        }
                }
            }
        }
        finally { _room.Release(); }
    }

    /// <summary>
    /// The size remembered per key (the largest measured): what a load without expectedBytes makes room for. Save it (browser storage, a file) and give it back with
    /// <see cref="SeedKnownSizes"/> after a reload, so the first load of a session is not an unknown size.
    /// </summary>
    public IReadOnlyDictionary<string, long> KnownSizes { get { lock (_sync) return new Dictionary<string, long>(_knownBytes, StringComparer.Ordinal); } }

    /// <summary>Remembered sizes from an earlier session (<see cref="KnownSizes"/>). A size measured in this session wins when it is larger.</summary>
    public void SeedKnownSizes(IEnumerable<KeyValuePair<string, long>> sizes)
    {
        ArgumentNullException.ThrowIfNull(sizes);
        lock (_sync)
            foreach (var (key, bytes) in sizes)
                if (!string.IsNullOrEmpty(key) && bytes > _knownBytes.GetValueOrDefault(key)) _knownBytes[key] = bytes;
    }

    // ------------------------------------------------------------------------------------------------------------------------ stats (Lore, SpawnGen offload policy, 2026-11-30)

    private sealed class Kind { public double Last = -1, Best = -1; public int Loads; public bool Seeded; }
    private sealed class Stat
    {
        public readonly Dictionary<string, Kind> Kinds = new(StringComparer.Ordinal);
        public double Last = -1, Best = -1, FirstRun = -1;
        public long PeakRun = -1;
        public int Loads;
    }
    private readonly Dictionary<string, Stat> _stats = new(StringComparer.Ordinal);
    private long _leaseSerial;          // every lease handed out: a first-run probe is "alone" when no other lease began in its window

    /// <summary>Raised after each load with what was measured (the size may still grow: a lazy model's weights are measured when its lease ends).</summary>
    public event Action<ModelStats>? Loaded;

    /// <summary>Every model key this manager measured or was given (<see cref="Seed"/>), resident or not, least recently used resident ones first, then the rest by key.</summary>
    public IReadOnlyList<ModelStats> Known
    {
        get
        {
            lock (_sync)
            {
                var keys = new HashSet<string>(_stats.Keys, StringComparer.Ordinal);
                keys.UnionWith(_knownBytes.Keys);
                return keys.Select(StatsOf).OrderBy(s => s.Resident ? 0 : 1)
                    .ThenBy(s => _entries.TryGetValue(s.Key, out var e) ? e.LastUsed : long.MaxValue).ThenBy(s => s.Key, StringComparer.Ordinal).ToList();
            }
        }
    }

    /// <summary>
    /// Figures from an earlier session (saved from <see cref="Known"/>), so a host can advertise real numbers before it loads anything again. The size follows
    /// <see cref="SeedKnownSizes"/> (a larger measured size wins); the load time counts as the best of its kind until a real load of that kind replaces it.
    /// </summary>
    public void Seed(string key, long deviceBytes, double loadSeconds, string? loadKind = null, double firstRunSeconds = -1, long peakRunBytes = -1)
    {
        ArgumentException.ThrowIfNullOrEmpty(key);
        lock (_sync)
        {
            if (deviceBytes > _knownBytes.GetValueOrDefault(key)) _knownBytes[key] = deviceBytes;
            var s = StatFor(key);
            if (loadSeconds >= 0)
            {
                var k = s.Kinds.TryGetValue(loadKind ?? "", out var have) ? have : s.Kinds[loadKind ?? ""] = new Kind();
                if (k.Loads == 0) { k.Last = loadSeconds; k.Best = loadSeconds; k.Seeded = true; }
                if (s.Loads == 0) { s.Last = loadSeconds; s.Best = s.Best < 0 ? loadSeconds : Math.Min(s.Best, loadSeconds); }
            }
            if (firstRunSeconds >= 0 && s.FirstRun < 0) s.FirstRun = firstRunSeconds;
            if (peakRunBytes >= 0 && s.PeakRun < 0) s.PeakRun = peakRunBytes;
        }
    }

    private Stat StatFor(string key) => _stats.TryGetValue(key, out var s) ? s : _stats[key] = new Stat();     // under _sync

    private ModelStats StatsOf(string key)                                                                     // under _sync
    {
        _stats.TryGetValue(key, out var s);
        bool resident = _entries.TryGetValue(key, out var e) && e.Model != null;
        var kinds = s == null ? new Dictionary<string, ModelLoadTimes>() : s.Kinds.ToDictionary(k => k.Key, k => new ModelLoadTimes(k.Value.Last, k.Value.Best, k.Value.Loads), StringComparer.Ordinal);
        return new ModelStats(key, _knownBytes.TryGetValue(key, out var b) ? b : -1, s?.Last ?? -1, s?.Best ?? -1, s?.Loads ?? 0, resident, s?.FirstRun ?? -1, s?.PeakRun ?? -1, kinds);
    }

    private ModelStats RecordLoad(string key, double seconds, string? loadKind)
    {
        lock (_sync)
        {
            var s = StatFor(key);
            var k = s.Kinds.TryGetValue(loadKind ?? "", out var have) ? have : s.Kinds[loadKind ?? ""] = new Kind();
            if (k.Seeded) { k.Seeded = false; k.Best = -1; }                       // the first real load of a kind replaces a seeded figure
            k.Last = seconds; k.Best = k.Best < 0 ? seconds : Math.Min(k.Best, seconds); k.Loads++;
            if (s.Loads == 0) s.Best = -1;
            s.Last = seconds; s.Best = s.Best < 0 ? seconds : Math.Min(s.Best, seconds); s.Loads++;
            return StatsOf(key);
        }
    }

    // the first lease after a load: its window (time, device allocation, and whether anything else could have grown the device meanwhile)
    internal sealed class RunProbe
    {
        public long StartTimestamp, AllocatedAtStart, SerialAfterStart, GrowthStartsAt;
        public int OthersLeasedAtStart;
        public int Done;                // 1 once recorded (lease end or ReportRun)
    }

    private RunProbe NewProbe(Entry entry)
    {
        long allocated = _device.AllocatedBytes;
        lock (_sync)
            return new RunProbe
            {
                StartTimestamp = System.Diagnostics.Stopwatch.GetTimestamp(), AllocatedAtStart = allocated, SerialAfterStart = Interlocked.Read(ref _leaseSerial),
                GrowthStartsAt = Interlocked.Read(ref _growthStarts), OthersLeasedAtStart = _entries.Values.Where(e => !ReferenceEquals(e, entry)).Sum(e => e.Leases) + (entry.Leases - 1),
            };
    }

    internal void ReportRun(object entryObject, RunProbe? probe, double seconds, long peakBytes)
    {
        var entry = (Entry)entryObject;
        if (probe != null) Interlocked.Exchange(ref probe.Done, 1);
        lock (_sync) { var s = StatFor(entry.Key); s.FirstRun = seconds; if (peakBytes >= 0) s.PeakRun = peakBytes; }
    }

    private void EndProbe(Entry entry, RunProbe? probe)
    {
        if (probe == null || Interlocked.Exchange(ref probe.Done, 1) != 0) return;
        double seconds = (System.Diagnostics.Stopwatch.GetTimestamp() - probe.StartTimestamp) / (double)System.Diagnostics.Stopwatch.Frequency;
        long allocated = _device.AllocatedBytes;
        lock (_sync)
        {
            bool alone = probe.OthersLeasedAtStart == 0 && Interlocked.Read(ref _leaseSerial) == probe.SerialAfterStart
                && Interlocked.Read(ref _growthStarts) == probe.GrowthStartsAt && Volatile.Read(ref _loadsRunning) == 0
                && _entries.Values.Where(e => !ReferenceEquals(e, entry)).Sum(e => e.Leases) == 0 && entry.Leases == 1;
            var s = StatFor(entry.Key);
            s.FirstRun = seconds;
            if (alone) s.PeakRun = Math.Max(0, allocated - probe.AllocatedAtStart);
        }
    }

    internal async Task EndLeaseAsync(object entryObject, RunProbe? probe = null)
    {
        var entry = (Entry)entryObject;
        EndProbe(entry, probe);
        Remeasure(entry);
        bool drop;
        lock (_sync)
        {
            entry.Leases--;
            entry.LastUsed = System.Diagnostics.Stopwatch.GetTimestamp();
            drop = entry.Leases == 0 && entry.DropWhenIdle && _entries.TryGetValue(entry.Key, out var e) && ReferenceEquals(e, entry);
        }
        if (drop) await DropAsync(e => ReferenceEquals(e, entry) && e.DropWhenIdle, ModelEvictionReason.Released).ConfigureAwait(false);
    }

    // a sync Dispose cannot drain the device: the model stays, and the next drop takes it like any idle model
    internal void EndLease(object entryObject, RunProbe? probe = null)
    {
        var entry = (Entry)entryObject;
        EndProbe(entry, probe);
        Remeasure(entry);
        lock (_sync) { entry.Leases--; entry.LastUsed = System.Diagnostics.Stopwatch.GetTimestamp(); }
    }

    internal void ReportLeakedLease(string key) => Log?.Invoke($"[ModelResidency] a lease of '{key}' was never disposed: the model stays on the device for good.");

    private void Fail(Entry entry, Exception ex)
    {
        lock (_sync)
            if (_entries.TryGetValue(entry.Key, out var e) && ReferenceEquals(e, entry)) _entries.Remove(entry.Key);
        entry.Ready.TrySetException(ex);
        _ = entry.Ready.Task.Exception;         // observed: the owner throws it itself
    }

    // ------------------------------------------------------------------------------------------------------------------------ room

    private long ModelBytes()
    {
        Holder[] holders;
        long sum;
        lock (_sync)
        {
            sum = _entries.Values.Sum(e => e.Model != null ? e.Bytes : e.Reserved);
            holders = _holders.Values.ToArray();
        }
        foreach (var h in holders) if (h.IsResident()) sum += h.Bytes();     // app code: never under the lock
        return sum;
    }

    // the largest size the manager knows: kept models, sizes remembered from earlier loads, registered holders now
    private long LargestKnownBytes(string forKey)
    {
        long max;
        Holder[] holders;
        lock (_sync)
        {
            max = _knownBytes.Count > 0 ? _knownBytes.Values.Max() : 0;
            foreach (var e in _entries.Values) if (e.Model != null) max = Math.Max(max, e.Bytes);
            holders = _holders.Values.Where(h => h.Key != forKey).ToArray();
        }
        foreach (var h in holders) max = Math.Max(max, h.Bytes());      // app code: never under the lock
        return max;
    }

    // free for a model of `forKey` (whose own reservation is in the table already, and must not count against itself); false = nobody can say
    private bool TryFree(long ownReserved, out long free)
    {
        bool known = _device.TryGetFree(out long measured);
        long loading;
        lock (_sync) loading = _entries.Values.Where(e => e.Model == null).Sum(e => e.Reserved) - ownReserved;
        free = known ? measured - loading : long.MaxValue;                    // what other loads are about to take
        // the device's own count is exact (with a budget set, ILGPU answers budget - allocated on every backend): the models' summed sizes only stand in where it cannot say.
        // Summed sizes overcount (Lore, RX 590, 2026-11-26: 7.3 GB of "kept models" with 4.9 GB allocated, a size measured over a load includes the run's idle scratch), and
        // capping by them made room earlier than needed ("-1555 MB free" with 809 MB really free).
        if (!known && BudgetBytes is long budget) { free = budget - (ModelBytes() - ownReserved); known = true; }   // ModelBytes counts the loads in flight already
        return known;
    }

    private async Task MakeRoomAsync(long want, string forKey)
    {
        long own;
        lock (_sync) own = _entries.TryGetValue(forKey, out var e) && e.Model == null ? e.Reserved : 0;
        if (!TryFree(own, out long free))
        {
            if (!_warnedNoBudget)
            {
                _warnedNoBudget = true;
                Log?.Invoke("[ModelResidency] this backend reports no free memory and no BudgetBytes is set: no model is ever dropped to make room. Set BudgetBytes.");
            }
            return;
        }
        if (want <= 0 && BudgetBytes != null)
        {
            long guess = UnknownSizeBytes ?? LargestKnownBytes(forKey);
            if (guess <= 0)
            {
                // nothing to go by, and on a small card the load itself is what over-allocates: everything idle goes first
                Log?.Invoke($"[ModelResidency] '{forKey}' has no known size and no model has been measured: dropping every idle model before it loads ({_device.AllocatedBytes >> 20} MB allocated " +
                    $"on the device, {ModelBytes() >> 20} MB of it kept models, {free >> 20} MB free{(BudgetBytes is long b ? $" of a {b >> 20} MB budget" : "")}). Pass expectedBytes or set UnknownSizeBytes.");
                await EvictUntilAsync(() => true, ModelEvictionReason.MakeRoom, forKey).ConfigureAwait(false);
                return;
            }
            Log?.Invoke($"[ModelResidency] '{forKey}' has no known size: making room for {guess >> 20} MB ({(UnknownSizeBytes != null ? "UnknownSizeBytes" : "the largest model measured so far")}).");
            want = guess;
        }
        long Short() => TryFree(own, out long f) ? want + ReserveBytes - f : 0;
        long shortfall = want + ReserveBytes - free;
        if (shortfall <= 0) return;
        long allocated = _device.AllocatedBytes, models = ModelBytes() - own;   // not the incoming model's own reservation (Lore: "kept models" read larger than "allocated")
        long reclaimed = _device.ReclaimIdle(shortfall);                      // idle scratch before any model (7.3 GB idle in pools on a 12 GB card, Vertex 2026-10-12)
        long stillShort = Short();
        // the arithmetic behind a drop, so a drop that looks wrong can be checked (Lore, 2026-11-25: 3.87 GB of models under 6 GB, and a 10 MB model dropped one: the budget counts
        // everything on the device, and the rest was not idle scratch)
        Log?.Invoke($"[ModelResidency] room for '{forKey}': needs {want >> 20} MB + reserve {ReserveBytes >> 20} MB, {free >> 20} MB free" +
            $"{(BudgetBytes is long budget ? $" of a {budget >> 20} MB budget" : "")}; {allocated >> 20} MB allocated on the device, {models >> 20} MB of it kept models, " +
            $"{Math.Max(0, allocated - models) >> 20} MB other (working buffers, caches, other code); idle scratch reclaimed {reclaimed >> 20} MB; " +
            (stillShort > 0 ? $"{stillShort >> 20} MB still short: dropping idle models." : "enough without dropping a model."));
        if (stillShort <= 0) return;
        await EvictUntilAsync(() => Short() > 0, ModelEvictionReason.MakeRoom, forKey).ConfigureAwait(false);
        long left = Short();
        if (left > 0)
            // a wrong budget must not make a workflow impossible (TJ, 2026-11-25): say so and load
            Log?.Invoke($"[ModelResidency] '{forKey}' ({want >> 20} MB) is {left >> 20} MB over what is free after dropping every idle model. Loading it anyway: if the device is lost or slow, this is why.");
    }

    // the planner's room: plan first (nothing dropped when it cannot fit), then reclaim idle scratch and drop only the planned victims, in order, until there is room
    private async Task MakeRoomPlannedAsync(long want, string forKey, Func<string, bool> mayDrop)
    {
        long own;
        lock (_sync) own = _entries.TryGetValue(forKey, out var e) && e.Model == null ? e.Reserved : 0;
        if (!TryFree(own, out long free)) return;                                // nothing limits (no figure, no budget)
        if (want <= 0)
        {
            long guess = UnknownSizeBytes ?? LargestKnownBytes(forKey);
            if (guess <= 0) throw new InvalidOperationException($"'{forKey}' has no known size: pass expectedBytes (or set UnknownSizeBytes) for a planned load.");
            want = guess;
        }
        long need = want + ReserveBytes;
        if (free >= need) return;
        long reclaimable = Math.Max(0, _device.AllocatedBytes - _device.HeldBytes);
        var (drops, needs, shortBytes) = PlanDrops(need, free + reclaimable, mayDrop, forKey);
        Log?.Invoke($"[ModelResidency] planned room for '{forKey}': needs {want >> 20} MB + reserve {ReserveBytes >> 20} MB, {free >> 20} MB free, {reclaimable >> 20} MB idle scratch; " +
            (shortBytes > 0 ? $"{shortBytes >> 20} MB short after the allowed drops: refused." : $"dropping {drops.Count} allowed model(s)."));
        if (shortBytes > 0) throw new ModelRoomException(forKey, shortBytes, needs);
        _device.ReclaimIdle(need - free);
        long Short() => TryFree(own, out long f) ? need - f : 0;
        int dropped = 0;
        foreach (var d in drops)
        {
            if (Short() <= 0) break;
            if (d.Entry != null)
            {
                bool idle;
                lock (_sync)
                {
                    idle = _entries.TryGetValue(d.Entry.Key, out var cur) && ReferenceEquals(cur, d.Entry) && d.Entry.Leases == 0 && d.Entry.Model != null;
                    if (idle) _entries.Remove(d.Entry.Key);                       // out of the table: nobody can lease it any more
                }
                if (!idle) continue;
                if (dropped == 0) await _device.DrainAsync().ConfigureAwait(false);
                DisposeModel(d.Entry, ModelEvictionReason.MakeRoom, forKey);
                dropped++;
            }
            else if (d.Holder != null && d.Holder.IsResident())
            {
                long bytes = d.Holder.Bytes();
                if (dropped == 0) await _device.DrainAsync().ConfigureAwait(false);
                if (await d.Holder.Evict().ConfigureAwait(false)) { dropped++; Report(new ModelEviction(d.Holder.Key, bytes, ModelEvictionReason.MakeRoom, forKey)); }
                else Log?.Invoke($"[ModelResidency] '{d.Holder.Key}' refused to unload (in use).");
            }
        }
        if (dropped > 0) await _device.DrainAsync().ConfigureAwait(false);        // (see EvictUntilAsync)
        long left = Short();
        // the sizes the plan used were wrong (a model held more or less than measured, an engine refused): the planned drops happened and it is still short. Refuse rather than load over.
        if (left > 0) throw new ModelRoomException(forKey, left, Array.Empty<ResidentModel>());
    }

    private async Task<int> EvictUntilAsync(Func<bool> more, ModelEvictionReason reason, string? forKey)
    {
        int dropped = 0;
        var refused = new HashSet<string>(StringComparer.Ordinal);
        while (more())
        {
            Entry? victim = null; Holder? holder = null;
            Holder[] holders;
            lock (_sync) holders = _holders.Values.Where(h => h.Key != forKey && !refused.Contains(h.Key)).ToArray();
            holders = holders.Where(h => h.IsResident()).ToArray();
            lock (_sync)
            {
                victim = _entries.Values.Where(e => e.Model != null && e.Leases == 0).OrderBy(e => e.LastUsed).FirstOrDefault();
                holder = holders.OrderBy(h => h.LastUsed).FirstOrDefault();
                if (victim != null && (holder == null || victim.LastUsed <= holder.LastUsed)) { holder = null; _entries.Remove(victim.Key); }   // out of the table: nobody can lease it any more
                else victim = null;
            }
            if (victim != null)
            {
                if (dropped == 0) await _device.DrainAsync().ConfigureAwait(false);
                DisposeModel(victim, reason, forKey);
                dropped++;
            }
            else if (holder != null)
            {
                long bytes = holder.Bytes();
                if (dropped == 0) await _device.DrainAsync().ConfigureAwait(false);
                if (await holder.Evict().ConfigureAwait(false)) { dropped++; Report(new ModelEviction(holder.Key, bytes, reason, forKey)); }
                else { refused.Add(holder.Key); Log?.Invoke($"[ModelResidency] '{holder.Key}' refused to unload (in use)."); }
            }
            else break;
        }
        // Once more, behind the drop: what comes next allocates, and WebKit gives the memory of destroyed buffers back only in such a wait (ILGPU's CollectAfterDestroyedBytes). Without it an iPhone holds the old model and the new one.
        if (dropped > 0) await _device.DrainAsync().ConfigureAwait(false);
        return dropped;
    }

    private async Task<int> DropAsync(Func<Entry, bool> which, ModelEvictionReason reason)
    {
        await _room.WaitAsync().ConfigureAwait(false);
        try
        {
            List<Entry> idle;
            lock (_sync)
            {
                var chosen = _entries.Values.Where(which).ToList();
                foreach (var e in chosen.Where(e => e.Leases > 0 || e.Model == null)) e.DropWhenIdle = true;       // in use or loading: when its last lease ends
                idle = chosen.Where(e => e.Leases == 0 && e.Model != null).ToList();
                foreach (var e in idle) _entries.Remove(e.Key);
            }
            if (idle.Count == 0) return 0;
            await _device.DrainAsync().ConfigureAwait(false);
            foreach (var e in idle) DisposeModel(e, reason, null);
            await _device.DrainAsync().ConfigureAwait(false);                       // (see EvictUntilAsync)
            return idle.Count;
        }
        finally { _room.Release(); }
    }

    private void DisposeModel(Entry entry, ModelEvictionReason reason, string? forKey)
    {
        Remeasure(entry);                                                     // what it holds now is what the drop frees
        try { entry.Model!.Dispose(); }
        catch (Exception ex) { Log?.Invoke($"[ModelResidency] disposing '{entry.Key}' threw {ex.GetType().Name}: {ex.Message}"); }
        entry.Model = null;
        Report(new ModelEviction(entry.Key, entry.Bytes, reason, forKey));
    }

    private void Report(ModelEviction eviction)
    {
        Log?.Invoke($"[ModelResidency] dropped '{eviction.Key}' ({eviction.Bytes >> 20} MB, {eviction.Reason}{(eviction.ForKey != null ? $" for '{eviction.ForKey}'" : "")}).");
        Evicted?.Invoke(eviction);
    }
}

/// <summary>A use of a kept model. The model is never dropped while a lease on it is alive; end it with <c>await using</c> when the run that uses the model ended.</summary>
public sealed class ModelLease<T> : IAsyncDisposable, IDisposable where T : class
{
    private readonly ModelResidency _owner;
    private readonly object _entry;
    private readonly ModelResidency.RunProbe? _probe;
    private int _ended;

    internal ModelLease(ModelResidency owner, object entry, T model, string key, ModelResidency.RunProbe? probe = null) { _owner = owner; _entry = entry; Model = model; Key = key; _probe = probe; }

    /// <summary>True for the first lease after the model loaded: its acquire-to-end time is recorded as <see cref="ModelStats.FirstRunSeconds"/> (hold it around exactly the first run).</summary>
    public bool IsFirstRunAfterLoad => _probe != null;

    /// <summary>
    /// Reports the first run's own figures (they replace the lease-window measurement): <paramref name="seconds"/> = the first run including its kernel / pipeline compiles,
    /// <paramref name="peakBytes"/> = its working set when the caller knows it (-1 = keep the measured one). Any lease may report; the latest report wins.
    /// </summary>
    public void ReportRun(double seconds, long peakBytes = -1)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(seconds);
        _owner.ReportRun(_entry, _probe, seconds, peakBytes);
    }

    /// <summary>The model.</summary>
    public T Model { get; }
    /// <summary>Its key.</summary>
    public string Key { get; }

    /// <summary>Ends the lease. A model released while it was leased (<see cref="ModelResidency.ReleaseAsync"/>) is dropped here when this was the last lease.</summary>
    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref _ended, 1) != 0) return;
        GC.SuppressFinalize(this);
        await _owner.EndLeaseAsync(_entry, _probe).ConfigureAwait(false);
    }

    /// <summary>
    /// For a model that loads its weights after <see cref="ModelResidency.AcquireAsync"/> returned (a lazy wrapper): makes room for <paramref name="bytes"/> more on the device before that load,
    /// as <see cref="ModelResidency.AcquireAsync"/> does before its own (idle scratch first, then the least recently used idle models; this one is leased, so it stays). Without it, only ILGPU's
    /// idle-scratch reclaim makes room for that allocation. The size is read again from <see cref="IDeviceSized"/> when the lease ends.
    /// <paramref name="bytes"/> 0 = the caller does not know: room for what this key was measured at before, less what the model holds now (nothing, for a model kept with its
    /// weights); for a key never measured, the unknown-size rule of <see cref="ModelResidency.AcquireAsync"/> (<see cref="ModelResidency.UnknownSizeBytes"/>, else the largest
    /// model measured, else every idle model dropped). Either way the measuring of a model that does not report its size starts here.
    /// </summary>
    public Task EnsureRoomAsync(long bytes = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(bytes);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _ended) != 0, this);
        return _owner.EnsureRoomForLeaseAsync(_entry, bytes);
    }

    /// <summary>Ends the lease without waiting for the device: a model released meanwhile stays until the next drop. Prefer <see cref="DisposeAsync"/>.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _ended, 1) != 0) return;
        GC.SuppressFinalize(this);
        _owner.EndLease(_entry, _probe);
    }

    /// <summary>A lease collected without being ended is reported, not silently ended: the model may be in use by code that dropped its lease.</summary>
    ~ModelLease() { if (Volatile.Read(ref _ended) == 0) _owner.ReportLeakedLease(Key); }
}
