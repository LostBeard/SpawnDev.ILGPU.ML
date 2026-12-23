namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Which MoE experts stay on the device when they do not all fit: maps (block, expert) to a slot of a pool and picks what to evict. Host
/// bookkeeping only; the caller owns the slot memory and uploads what <see cref="Admit(int, ReadOnlySpan{int}, Span{int}, Span{bool}, ReadOnlySpan{int}, int)"/> reports missing.
/// </summary>
/// <remarks>
/// Eviction = lowest DECAYED FREQUENCY: every use counts 1, and a use loses half its weight every <c>halfLifeTokens</c> tokens. MEASURED 2026-12-21 on a
/// Qwen4 routing trace (2,000 tokens, 40 blocks, top 8 of 256; tools/qwen4exp-ref/sim_expert_cache.py, scored on the second half) at 2,925 slots
/// (6 GB): LRU 83.7% hits, the most used experts of the first half pinned 80.2%, this 85.6%, the best possible without prefetch 93.0%. One pool for
/// every block beat an even split between blocks, so a pool has as few PARTS as it can: a part is a run of slots that only its own blocks use, for slots of another size or in another
/// device buffer (<see cref="ExpertStore.Divide"/>). The count survives an eviction, so an expert that comes back is not treated as new.
/// <para>Since 2026-12-23 there are two counts: that one forgets what a conversation is about within a page, so a slow one with a half-life of <c>slowHalfLife</c> tokens stands beside it, scaled so that an expert in steady use
/// has the same in both. An expert's worth is fast + slowWeight * slow. SIMULATED on the same trace at 5,660 slots, tokens 500 to 1,400: 9.0 blocks a token with a missing expert instead of 10.0, 11.2 uploads instead of 12.7; back
/// on the topic after 179 tokens of another text 14.7 instead of 17.3; in that other text 17.3 instead of 16.8. The slow count can be kept for the next visit (<see cref="SlowCounts"/>).</para>
/// </remarks>
internal sealed class ExpertSlotPolicy
{
    private readonly int _blocks, _experts;
    private readonly double _halfLife, _slowLife, _slowWeight;
    // each (block, expert)'s decayed use counts, as of token _from: a use at token t adds 2^((t - _from) / half-life), so nothing has to be aged
    private readonly double[] _fast, _slow;
    private long _from;
    private readonly int[] _slotOf;                 // (block, expert) -> slot, -1 = not on the device; written by Place only
    private readonly bool[] _hasMoved;
    private readonly List<int> _moved = new();      // the (block, expert)s that came or went since TakeMoved
    private readonly int[] _keyOf;                  // slot -> (block, expert), -1 = free
    private readonly double[] _slotFast, _slotSlow; // both counts by slot, times the block's cost (the eviction scan reads only these); _slotFast is +infinity while a step needs the slot
    private readonly double[] _cost;                // by block: what an upload costs, 1 = the cheapest block's
    private int _walkBlock = -1;                    // the block a prompt is in (AdmitPrompt .. EndPrompt): its experts keep their slots, and evictions follow the walk through the blocks, see WalkOrder
    private bool _walkAgain;                        // another pass over all blocks follows this one
    private double _walkEnd, _walkSlow;             // the clock (in half-lives) at the end of this pass, and what a slow count is worth then
    private readonly int[] _partOf;                 // block -> part
    private readonly int[] _firstSlot;              // part -> its first slot; one more at the end
    private readonly Stack<int>[] _free;            // by part
    private double[] _victimPriority = new double[8];
    private int[] _victimSlot = new int[8];
    private long _token;

    public int Slots => _keyOf.Length;
    /// <summary>The slots this block can use: those of its part.</summary>
    public int SlotsFor(int block) => _firstSlot[_partOf[block] + 1] - _firstSlot[_partOf[block]];
    /// <summary>Experts found on the device / not found, since construction.</summary>
    public long Hits { get; private set; }
    public long Misses { get; private set; }

    public ExpertSlotPolicy(int blocks, int experts, int slots, double halfLifeTokens = 32, double slowHalfLife = SlowHalfLife, double slowWeight = SlowWeight)
        : this(experts, new int[Math.Max(blocks, 0)], new[] { (int)Math.Min(slots, (long)blocks * experts) }, halfLifeTokens, slowHalfLife, slowWeight)
    {
    }

    /// <summary>A pool in parts: block b uses only the <paramref name="slotsOf"/>[<paramref name="partOf"/>[b]] slots of its part. The slots are numbered part after part.</summary>
    public ExpertSlotPolicy(int experts, int[] partOf, int[] slotsOf, double halfLifeTokens = 32, double slowHalfLife = SlowHalfLife, double slowWeight = SlowWeight)
    {
        if (!(slowHalfLife >= halfLifeTokens) || !(slowWeight >= 0)) throw new ArgumentOutOfRangeException(nameof(slowHalfLife), $"half-lives {halfLifeTokens} and {slowHalfLife}, weight {slowWeight}");
        int blocks = partOf.Length, slots = slotsOf.Sum();
        if (blocks <= 0 || experts <= 0 || slotsOf.Any(s => s <= 0) || partOf.Any(p => (uint)p >= (uint)slotsOf.Length) || !(halfLifeTokens > 0))
            throw new ArgumentOutOfRangeException(nameof(slotsOf), $"blocks {blocks}, experts {experts}, slots {string.Join(" + ", slotsOf)}, half-life {halfLifeTokens}: all must be positive, and every block needs a part");
        _blocks = blocks; _experts = experts; _halfLife = halfLifeTokens; _slowLife = slowHalfLife; _slowWeight = slowWeight; _partOf = partOf;
        _firstSlot = new int[slotsOf.Length + 1];
        for (int p = 0; p < slotsOf.Length; p++) _firstSlot[p + 1] = _firstSlot[p] + slotsOf[p];
        _fast = new double[blocks * experts]; _slow = new double[blocks * experts];
        _slotOf = new int[blocks * experts];
        Array.Fill(_slotOf, -1);
        _hasMoved = new bool[blocks * experts];
        _keyOf = new int[slots];
        Array.Fill(_keyOf, -1);
        _slotFast = new double[slots]; _slotSlow = new double[slots]; _cost = new double[blocks]; Array.Fill(_cost, 1);
        _free = new Stack<int>[slotsOf.Length];
        for (int p = 0; p < _free.Length; p++) { _free[p] = new(); for (int s = _firstSlot[p + 1] - 1; s >= _firstSlot[p]; s--) _free[p].Push(s); }
    }

    /// <summary>What an upload of this block's experts costs more than the cheapest block's, as log2 of the ratio: what is dear to bring back stays longer. Set before the first step.</summary>
    public void SetDearness(int block, double log2Ratio) => _cost[block] = Math.Pow(2, log2Ratio);

    /// <summary>The slot holding this expert, or -1.</summary>
    public int SlotOf(int block, int expert) => _slotOf[Key(block, expert)];

    private void Place(int key, int slot)
    {
        _slotOf[key] = slot;
        if (!_hasMoved[key]) { _hasMoved[key] = true; _moved.Add(key); }
    }

    /// <summary>Every expert that got a slot or lost it since the last call, as block * experts + expert, once each; where it is now says <see cref="SlotOf"/>.</summary>
    public int[] TakeMoved()
    {
        var moved = _moved.ToArray();
        foreach (int key in moved) _hasMoved[key] = false;
        _moved.Clear();
        return moved;
    }

    /// <summary>Whether <see cref="TakeMoved"/> has something to say.</summary>
    public bool HasMoved => _moved.Count > 0;

    /// <summary>Moves the clock the decay runs on: by one for a decoded token, by its length for a prompt.</summary>
    public void NextToken(int tokens = 1) => Token += tokens;

    /// <summary>The clock: tokens so far. Parts of a prompt that take turns set it to where each of them is.</summary>
    public long Token
    {
        get => _token;
        set
        {
            _token = value; double age = value - _from; if (age <= 256 * _halfLife) return;
            // long before a count leaves the range of a double: all of them as of now
            double fast = Math.Pow(2, -age / _halfLife), slow = Math.Pow(2, -age / _slowLife); _from = value;
            for (int k = 0; k < _fast.Length; k++) { _fast[k] *= fast; _slow[k] *= slow; }
            for (int s = 0; s < _slotFast.Length; s++) { _slotFast[s] *= fast; _slotSlow[s] *= slow; }
        }
    }

    /// <summary>Half-life of the slow count in tokens, and its weight beside the fast one.</summary>
    internal const double SlowHalfLife = 256, SlowWeight = 1;

    // What a slow count is worth at a token, in the fast one's unit
    private double SlowRate(double token) => _slowWeight * _halfLife / _slowLife * Math.Pow(2, (token - _from) * (1 / _halfLife - 1 / _slowLife));

    // The slot holds this expert: its counts, for the eviction scan
    private void Weigh(int slot, int key) { double cost = _cost[key / _experts]; _slotFast[slot] = _fast[key] * cost; _slotSlow[slot] = _slow[key] * cost; }

    /// <summary>The slow count of every (block * experts + expert) as of now: what the conversations were about, to be kept for the next visit.</summary>
    public float[] SlowCounts() { double now = Math.Pow(2, (_from - _token) / _slowLife); return Array.ConvertAll(_slow, c => (float)(c * now)); }

    /// <summary>Adds the <see cref="SlowCounts"/> of an earlier visit to what was counted since.</summary>
    public void AddSlowCounts(ReadOnlySpan<float> counts)
    {
        if (counts.Length != _slow.Length) throw new ArgumentException($"{counts.Length} counts, the pool has {_blocks} blocks of {_experts} experts", nameof(counts));
        double now = Math.Pow(2, (_token - _from) / _slowLife);
        for (int k = 0; k < counts.Length; k++)
        {
            if (!(counts[k] > 0) || float.IsInfinity(counts[k])) continue;
            _slow[k] += counts[k] * now; if (_slotOf[k] is >= 0 and int s) _slotSlow[s] = _slow[k] * _cost[k / _experts];
        }
    }

    /// <summary>The experts that were used and are not on the device, as block * experts + expert, the one worth most first.</summary>
    public int[] MostUsedAbsent()
    {
        double rate = SlowRate(_token); double Worth(int k) => (_fast[k] + _slow[k] * rate) * _cost[k / _experts];
        return Enumerable.Range(0, _slotOf.Length).Where(k => _slotOf[k] < 0 && Worth(k) > 0).OrderByDescending(Worth).ThenBy(k => k).ToArray();
    }

    /// <summary>A free slot for an expert nobody asked for now; false when its part has none, or it has one already. Nothing is evicted, and no hit or miss is counted. The caller uploads it, or calls <see cref="Forget"/>.</summary>
    public bool TryTakeFree(int block, int expert, out int slot)
    {
        int key = Key(block, expert); slot = -1;
        if (_slotOf[key] >= 0 || !_free[_partOf[block]].TryPop(out int s)) return false;
        _keyOf[s] = key; Place(key, slot = s); Weigh(s, key);
        return true;
    }

    /// <summary>
    /// One block's step: gives every expert in <paramref name="experts"/> (distinct ids) a slot. <paramref name="missed"/>[i] = the caller must upload
    /// expert i into <paramref name="slots"/>[i] before the block's kernels read it. None of this step's experts is evicted for another of them.
    /// Returns the number of misses. If an upload then fails, call <see cref="Forget"/> for it, or a later step reads a slot that was never filled.
    /// A step of several <paramref name="tokens"/>: <paramref name="uses"/>[i] = how many of them picked expert i.
    /// </summary>
    public int Admit(int block, ReadOnlySpan<int> experts, Span<int> slots, Span<bool> missed, ReadOnlySpan<int> uses = default, int tokens = 1)
    {
        EndPrompt();
        return Admit(block, experts, uses, tokens, slots, missed);
    }

    /// <summary>
    /// <see cref="Admit(int, ReadOnlySpan{int}, Span{int}, Span{bool}, ReadOnlySpan{int}, int)"/> for all experts a block needs for <paramref name="tokens"/> tokens at once; <paramref name="uses"/>[i] = how many of them
    /// picked expert i. With <paramref name="walk"/> the block's experts keep their slots until <see cref="EndPrompt"/> (or a call for another block), so that all parts of a prompt that are under way
    /// together find them, and evictions follow the prompt's walk through the blocks: what is needed last is known, and "least recently used" would evict exactly what the next pass needs first.
    /// <paramref name="again"/> (another pass follows): the blocks just behind go first, and dear ones only when nothing cheap is left. The last pass: behind the walk goes what was used rarely, then
    /// what is still ahead, and last what the decoding that follows will ask for all the time. <paramref name="end"/>: the clock (<see cref="Token"/>) at the end of the pass. Without
    /// <paramref name="walk"/>: a short prompt, evicted for as in decoding.
    /// </summary>
    public int AdmitPrompt(int block, ReadOnlySpan<int> experts, ReadOnlySpan<int> uses, int tokens, long end, bool again, bool walk, Span<int> slots, Span<bool> missed)
    {
        if (block != _walkBlock || !walk) EndPrompt();
        _walkBlock = walk ? block : -1; _walkAgain = again; _walkEnd = end / _halfLife; _walkSlow = SlowRate(end);
        return Admit(block, experts, uses, tokens, slots, missed);
    }

    private int Admit(int block, ReadOnlySpan<int> experts, ReadOnlySpan<int> uses, int tokens, Span<int> slots, Span<bool> missed)
    {
        int n = experts.Length;
        if (n > SlotsFor(block)) throw new ArgumentException($"a step needs {n} experts at once, the pool has {SlotsFor(block)} slots for block {block}", nameof(experts));
        var free = _free[_partOf[block]];
        // what one use counts now. m uses spread over the last `tokens` tokens count m times the mean of their decay
        double One(double life) => Math.Pow(2, (_token - _from) / life) * (tokens <= 1 ? 1 : life / Math.Log(2) / tokens * (1 - Math.Pow(2, -tokens / life)));
        double fast = One(_halfLife), slow = One(_slowLife);
        int misses = 0;
        for (int i = 0; i < n; i++)
        {
            int key = Key(block, experts[i]);
            int times = uses.IsEmpty ? 1 : uses[i]; _fast[key] += times * fast; _slow[key] += times * slow;
            int s = _slotOf[key];
            slots[i] = s;
            missed[i] = s < 0;
            if (s < 0) misses++; else _slotFast[s] = double.PositiveInfinity;
        }
        if (misses > 0)
        {
            int evict = Math.Max(0, misses - free.Count);
            if (evict > 0) FindVictims(evict, _partOf[block]);
            int v = 0;
            for (int i = 0; i < n; i++)
            {
                if (!missed[i]) continue;
                int s;
                if (!free.TryPop(out s)) { s = _victimSlot[v++]; Place(_keyOf[s], -1); }
                int key = Key(block, experts[i]);
                _keyOf[s] = key; Place(key, s); slots[i] = s;
            }
        }
        for (int i = 0; i < n; i++) { Weigh(slots[i], _keyOf[slots[i]]); if (_walkBlock >= 0) _slotFast[slots[i]] = double.PositiveInfinity; }      // a prompt's keep theirs until EndPrompt
        Hits += n - misses; Misses += misses;
        return misses;
    }

    /// <summary>
    /// Slots for the experts that a prompt will probably need later in the block it is in, or in the next one (after <see cref="AdmitPrompt"/>): the first of <paramref name="candidates"/> that are not
    /// on the device, at most <paramref name="slots"/>.Length. <paramref name="chosen"/>[i] = the expert the caller uploads into <paramref name="slots"/>[i]. It takes the place only of experts behind
    /// the walk, never of one this block or a block ahead needs. Their priority stays what earlier uses made it: a wrong guess is the first to go afterwards. Neither a hit nor a miss is counted.
    /// Nothing in a short prompt (<see cref="AdmitPrompt"/> evicted as in decoding): there the running block's experts are not held. Returns how many were given a slot.
    /// </summary>
    public int ReservePrompt(int next, ReadOnlySpan<int> candidates, Span<int> chosen, Span<int> slots)
    {
        if (_walkBlock < 0) return 0;
        int n = 0;
        foreach (int e in candidates)
        {
            if (n == slots.Length) break;
            if (_slotOf[Key(next, e)] < 0) chosen[n++] = e;
        }
        if (n == 0) return 0;
        var free = _free[_partOf[next]];
        int victims = n > free.Count ? FindVictims(n - free.Count, _partOf[next]) : 0, v = 0, done = 0;
        for (; done < n; done++)
        {
            if (!free.TryPop(out int s))
            {
                if (v == victims || !(_walkAgain ? _victimPriority[v] <= -_blocks / 2.0 : _victimPriority[v] < Ahead - _blocks)) break;     // behind the walk, and cheap when it comes round again
                s = _victimSlot[v++]; Place(_keyOf[s], -1);
            }
            int key = Key(next, chosen[done]);
            _keyOf[s] = key; Place(key, s); Weigh(s, key); if (next == _walkBlock) _slotFast[s] = double.PositiveInfinity; slots[done] = s;
        }
        return done;
    }

    /// <summary>All parts of the prompt are through the block and its uploads are sent: its experts may give up their slots again.</summary>
    public void EndPrompt()
    {
        if (_walkBlock < 0) return;
        for (int e = 0; e < _experts; e++) if (_slotOf[Key(_walkBlock, e)] is >= 0 and int s) Weigh(s, Key(_walkBlock, e));
        _walkBlock = -1;
    }

    // Eviction order during a prompt's walk, smallest first. Every block needs most of its experts in every pass, so an expert's worth is the upload it saves at its next use, if it stays that long.
    private const double Ahead = 1e9;
    private double Often => 1.5 + Math.Log2((1 + _slowWeight) * _halfLife / 32);      // log2 of the worth of an expert that one token in 16 picks all the time (2.8 for the fast count alone at a half-life of 32)
    private double WalkOrder(int slot)
    {
        double p = _slotFast[slot];
        if (double.IsPositiveInfinity(p)) return p;
        int b = _keyOf[slot] / _experts, blocksUntil = (b - _walkBlock - 1 + _blocks) % _blocks;
        double far = (_cost[b] > 1 ? 2 * _blocks : 0) - blocksUntil;
        if (_walkAgain) return far;
        p = Math.Log2(p + _slotSlow[slot] * _walkSlow) + _from / _halfLife;       // on the clock of _walkEnd
        // the last pass: behind the walk, what decoding will rarely ask for; then what is still ahead (one upload each, which can hide behind kernels); last what decoding asks for all the time
        return b > _walkBlock ? Ahead + far : p < _walkEnd + Often ? p : 2 * Ahead + p;
    }

    /// <summary>The expert is not on the device after all (its upload failed): frees its slot.</summary>
    public void Forget(int block, int expert)
    {
        int key = Key(block, expert), s = _slotOf[key];
        if (s < 0) return;
        Place(key, -1); _keyOf[s] = -1; _slotFast[s] = _slotSlow[s] = 0;
        _free[_partOf[block]].Push(s);
    }

    // The `count` lowest-priority slots of a part, in one pass over it (ties: the lower (block, expert) first, so a run is reproducible). Only called with
    // no free slot left, so every slot holds an expert; this step's own experts sit at +infinity and `count` never reaches them (count + theirs <= SlotsFor).
    private int FindVictims(int count, int part)
    {
        if (_victimSlot.Length < count) { _victimSlot = new int[count]; _victimPriority = new double[count]; }
        int found = 0; double rate = SlowRate(_token);
        for (int s = _firstSlot[part]; s < _firstSlot[part + 1]; s++)
        {
            if (_keyOf[s] < 0) continue;
            double p = _walkBlock < 0 ? _slotFast[s] + _slotSlow[s] * rate : WalkOrder(s);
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
