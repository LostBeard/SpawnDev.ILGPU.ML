namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Which MoE experts stay on the device when they do not all fit: maps (block, expert) to a slot of one shared pool and picks what to evict. Host
/// bookkeeping only; the caller owns the slot memory and uploads what <see cref="Admit"/> reports missing.
/// </summary>
/// <remarks>
/// Eviction = lowest DECAYED FREQUENCY: every use counts 1, and a use loses half its weight every <c>halfLifeTokens</c> tokens. MEASURED 2026-12-21 on a
/// Qwen4 routing trace (2,000 tokens, 40 blocks, top 8 of 256; tools/qwen4exp-ref/sim_expert_cache.py, scored on the second half) at 2,925 slots
/// (6 GB): LRU 83.7% hits, the most used experts of the first half pinned 80.2%, this 85.6%, the best possible without prefetch 93.0%. One pool for
/// every block beat an even split between blocks. The count survives an eviction, so an expert that comes back is not treated as new.
/// </remarks>
internal sealed class ExpertSlotPolicy
{
    private readonly int _blocks, _experts;
    private readonly double _halfLife;
    // log2 of each (block, expert)'s decayed use count, measured from token 0: a use at token t adds 2^(t / halfLife), so nothing has to be aged
    private readonly double[] _priority;
    private readonly int[] _slotOf;                 // (block, expert) -> slot, -1 = not on the device
    private readonly int[] _keyOf;                  // slot -> (block, expert), -1 = free
    private readonly double[] _slotPriority;        // _priority by slot (the eviction scan reads this one array); +infinity while a step needs the slot
    private readonly Stack<int> _free = new();
    private double[] _victimPriority = new double[8];
    private int[] _victimSlot = new int[8];
    private long _token;

    public int Slots => _keyOf.Length;
    /// <summary>Experts found on the device / not found, since construction.</summary>
    public long Hits { get; private set; }
    public long Misses { get; private set; }

    public ExpertSlotPolicy(int blocks, int experts, int slots, double halfLifeTokens = 32)
    {
        if (blocks <= 0 || experts <= 0 || slots <= 0 || !(halfLifeTokens > 0))
            throw new ArgumentOutOfRangeException(nameof(slots), $"blocks {blocks}, experts {experts}, slots {slots}, half-life {halfLifeTokens}: all must be positive");
        _blocks = blocks; _experts = experts; _halfLife = halfLifeTokens;
        slots = (int)Math.Min(slots, (long)blocks * experts);
        _priority = new double[blocks * experts];
        Array.Fill(_priority, double.NegativeInfinity);
        _slotOf = new int[blocks * experts];
        Array.Fill(_slotOf, -1);
        _keyOf = new int[slots];
        Array.Fill(_keyOf, -1);
        _slotPriority = new double[slots];
        for (int s = slots - 1; s >= 0; s--) _free.Push(s);
    }

    /// <summary>The slot holding this expert, or -1.</summary>
    public int SlotOf(int block, int expert) => _slotOf[Key(block, expert)];

    /// <summary>Moves the clock the decay runs on: by one for a decoded token, by its length for a prompt.</summary>
    public void NextToken(int tokens = 1) => _token += tokens;

    /// <summary>
    /// One block's step: gives every expert in <paramref name="experts"/> (distinct ids) a slot. <paramref name="missed"/>[i] = the caller must upload
    /// expert i into <paramref name="slots"/>[i] before the block's kernels read it. None of this step's experts is evicted for another of them.
    /// Returns the number of misses. If an upload then fails, call <see cref="Forget"/> for it, or a later step reads a slot that was never filled.
    /// </summary>
    public int Admit(int block, ReadOnlySpan<int> experts, Span<int> slots, Span<bool> missed)
    {
        int n = experts.Length;
        if (n > Slots) throw new ArgumentException($"a step needs {n} experts at once, the pool has {Slots} slots", nameof(experts));
        double now = _token / _halfLife;
        int misses = 0;
        for (int i = 0; i < n; i++)
        {
            int key = Key(block, experts[i]);
            double old = _priority[key];
            _priority[key] = double.IsNegativeInfinity(old) ? now : Math.Max(old, now) + Math.Log2(1 + Math.Pow(2, -Math.Abs(old - now)));
            int s = _slotOf[key];
            slots[i] = s;
            missed[i] = s < 0;
            if (s < 0) misses++; else _slotPriority[s] = double.PositiveInfinity;
        }
        if (misses > 0)
        {
            int evict = Math.Max(0, misses - _free.Count);
            if (evict > 0) FindVictims(evict);
            int v = 0;
            for (int i = 0; i < n; i++)
            {
                if (!missed[i]) continue;
                int s;
                if (!_free.TryPop(out s)) { s = _victimSlot[v++]; _slotOf[_keyOf[s]] = -1; }
                int key = Key(block, experts[i]);
                _keyOf[s] = key; _slotOf[key] = s; slots[i] = s;
            }
        }
        for (int i = 0; i < n; i++) _slotPriority[slots[i]] = _priority[_keyOf[slots[i]]];
        Hits += n - misses; Misses += misses;
        return misses;
    }

    /// <summary>
    /// Slots for experts that <paramref name="block"/>'s next step will probably pick: the first of <paramref name="candidates"/> (best first) that are not on the
    /// device, at most <paramref name="slots"/>.Length. <paramref name="chosen"/>[i] = the expert the caller uploads into <paramref name="slots"/>[i]. Each gets the
    /// priority of a use one half-life ago, so a wrong guess is among the first to go, and it only takes the place of an expert below that. An expert used at the current
    /// token is above it, so the slots the running step reads are safe. Neither a hit nor a miss is counted. Returns how many were given a slot.
    /// </summary>
    public int Reserve(int block, ReadOnlySpan<int> candidates, Span<int> chosen, Span<int> slots)
    {
        double given = _token / _halfLife - 1;
        int n = 0;
        foreach (int e in candidates)
        {
            if (n == slots.Length) break;
            if (_slotOf[Key(block, e)] < 0) chosen[n++] = e;
        }
        if (n == 0) return 0;
        int victims = n > _free.Count ? FindVictims(n - _free.Count) : 0, v = 0, done = 0;
        for (; done < n; done++)
        {
            if (!_free.TryPop(out int s))
            {
                if (v == victims || !(_victimPriority[v] < given)) break;
                s = _victimSlot[v++]; _slotOf[_keyOf[s]] = -1;
            }
            int key = Key(block, chosen[done]);
            _priority[key] = Math.Max(_priority[key], given);
            _keyOf[s] = key; _slotOf[key] = s; _slotPriority[s] = _priority[key]; slots[done] = s;
        }
        return done;
    }

    /// <summary>The expert is not on the device after all (its upload failed): frees its slot.</summary>
    public void Forget(int block, int expert)
    {
        int key = Key(block, expert), s = _slotOf[key];
        if (s < 0) return;
        _slotOf[key] = -1; _keyOf[s] = -1; _slotPriority[s] = 0;
        _free.Push(s);
    }

    // The `count` lowest-priority slots, in one pass over the pool (ties: the lower (block, expert) first, so a run is reproducible). Only called with
    // no free slot left, so every slot holds an expert; this step's own experts sit at +infinity and `count` never reaches them (count + theirs <= Slots).
    private int FindVictims(int count)
    {
        if (_victimSlot.Length < count) { _victimSlot = new int[count]; _victimPriority = new double[count]; }
        int found = 0;
        for (int s = 0; s < _slotPriority.Length; s++)
        {
            double p = _slotPriority[s];
            if (_keyOf[s] < 0) continue;
            if (found == count && !Before(p, s, _victimPriority[count - 1], _victimSlot[count - 1])) continue;
            int at = found < count ? found++ : count - 1;
            while (at > 0 && Before(p, s, _victimPriority[at - 1], _victimSlot[at - 1]))
            {
                _victimPriority[at] = _victimPriority[at - 1]; _victimSlot[at] = _victimSlot[at - 1]; at--;
            }
            _victimPriority[at] = p; _victimSlot[at] = s;
        }
        return found;
    }

    private bool Before(double p, int slot, double q, int other) => p < q || (p == q && _keyOf[slot] < _keyOf[other]);

    private int Key(int block, int expert)
    {
        if ((uint)block >= (uint)_blocks || (uint)expert >= (uint)_experts)
            throw new ArgumentOutOfRangeException(nameof(expert), $"block {block} of {_blocks}, expert {expert} of {_experts}");
        return block * _experts + expert;
    }
}
