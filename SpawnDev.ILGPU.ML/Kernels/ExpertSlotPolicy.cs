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
/// <para>Tried and left out (simulated on eight texts, 12-23): a second count with a half-life of 128 to 1,024 tokens beside this one. 3 to 5 % fewer blocks with a missing expert within a text, 1 to 4 % more in a talk that changes topic every 300 tokens.</para>
/// </remarks>
internal sealed class ExpertSlotPolicy
{
    private readonly int _blocks, _experts;
    private readonly double _halfLife;
    // log2 of each (block, expert)'s decayed use count, measured from token 0: a use at token t adds 2^(t / halfLife), so nothing has to be aged
    private readonly double[] _priority;
    private readonly int[] _slotOf;                 // (block, expert) -> slot, -1 = not on the device; written by Place only
    private readonly bool[] _hasMoved;
    private readonly List<int> _moved = new();      // the (block, expert)s that came or went since TakeMoved
    private readonly int[] _keyOf;                  // slot -> (block, expert), -1 = free
    private readonly double[] _slotPriority;        // _priority by slot, plus the block's Dearness (the eviction scan reads this one array); +infinity while a step needs the slot
    private readonly double[] _dearness;            // by block
    private int _walkBlock = -1;                    // the block a prompt is in (AdmitPrompt .. EndPrompt): its experts keep their slots, and evictions follow the walk through the blocks, see WalkOrder
    private bool _walkAgain;                        // another pass over all blocks follows this one
    private double _walkEnd;                        // the clock (in half-lives) at the end of this pass
    private readonly int[] _partOf;                 // block -> part
    private readonly int[] _firstSlot;              // part -> its first slot; one more at the end. The numbers have room for the most slots a part can ever have
    private readonly int[] _has;                    // part -> how many slots it has now, from its first one on (Resize)
    private readonly Stack<int>[] _free;            // by part
    private double[] _victimPriority = new double[8];
    private int[] _victimSlot = new int[8];
    private long _token, _listAt = -1;              // _listAt: the clock when StartFrom last counted a list on top

    public int Slots { get; private set; }
    /// <summary>The slots this block can use: those of its part.</summary>
    public int SlotsFor(int block) => _has[_partOf[block]];
    /// <summary>Experts found on the device / not found, since construction.</summary>
    public long Hits { get; private set; }
    public long Misses { get; private set; }
    /// <summary><see cref="Misses"/> by block.</summary>
    public long[] MissesOf { get; }

    public ExpertSlotPolicy(int blocks, int experts, int slots, double halfLifeTokens = 32) : this(experts, new int[Math.Max(blocks, 0)], new[] { (int)Math.Min(slots, (long)blocks * experts) }, halfLifeTokens)
    {
    }

    /// <summary>A pool in parts: block b uses only the <paramref name="slotsOf"/>[<paramref name="partOf"/>[b]] slots of its part. The slots are numbered part after part, with room for <paramref name="mostOf"/> in each (null: a part keeps its size).</summary>
    public ExpertSlotPolicy(int experts, int[] partOf, int[] slotsOf, double halfLifeTokens = 32, int[]? mostOf = null)
    {
        int blocks = partOf.Length, slots = (mostOf ??= slotsOf).Sum();
        if (blocks <= 0 || experts <= 0 || slotsOf.Any(s => s <= 0) || partOf.Any(p => (uint)p >= (uint)slotsOf.Length) || !(halfLifeTokens > 0))
            throw new ArgumentOutOfRangeException(nameof(slotsOf), $"blocks {blocks}, experts {experts}, slots {string.Join(" + ", slotsOf)}, half-life {halfLifeTokens}: all must be positive, and every block needs a part");
        if (mostOf.Length != slotsOf.Length || mostOf.Zip(slotsOf).Any(x => x.First < x.Second)) throw new ArgumentException($"at most {string.Join(" + ", mostOf)} slots, {string.Join(" + ", slotsOf)} now", nameof(mostOf));
        MissesOf = new long[blocks]; Slots = slotsOf.Sum(); _has = (int[])slotsOf.Clone(); _blocks = blocks; _experts = experts; _halfLife = halfLifeTokens; _partOf = partOf;
        _firstSlot = new int[slotsOf.Length + 1];
        for (int p = 0; p < slotsOf.Length; p++) _firstSlot[p + 1] = _firstSlot[p] + mostOf[p];
        _priority = new double[blocks * experts];
        Array.Fill(_priority, double.NegativeInfinity);
        _slotOf = new int[blocks * experts];
        Array.Fill(_slotOf, -1);
        _hasMoved = new bool[blocks * experts];
        _keyOf = new int[slots];
        Array.Fill(_keyOf, -1);
        _slotPriority = new double[slots]; _dearness = new double[blocks];
        _free = new Stack<int>[slotsOf.Length];
        for (int p = 0; p < _free.Length; p++) { _free[p] = new(); for (int s = _firstSlot[p] + _has[p] - 1; s >= _firstSlot[p]; s--) _free[p].Push(s); }
    }

    /// <summary>What an upload of this block's experts costs more than the cheapest block's, as log2 of the ratio: what is dear to bring back stays longer. Set before the first step.</summary>
    public void SetDearness(int block, double log2Ratio) => _dearness[block] = log2Ratio;

    /// <summary>
    /// Goes on for <paramref name="old"/>, whose pool was closed for one of another size: its counts, its clock and what an upload costs. No expert is on the device yet; those that were count as moved (<see cref="TakeMoved"/>).
    /// Returns what has to come, as <see cref="StartFrom"/> does: the experts of most use so far, for every slot.
    /// </summary>
    public (int Comes, int Leaves)[] Follow(ExpertSlotPolicy old)
    {
        if (old._slotOf.Length != _slotOf.Length || old._experts != _experts) throw new ArgumentException($"{old._blocks} blocks of {old._experts} experts, this pool is for {_blocks} of {_experts}", nameof(old));
        old._priority.CopyTo(_priority, 0); old._dearness.CopyTo(_dearness, 0); _token = old._token; _listAt = old._listAt; Hits = old.Hits; Misses = old.Misses; old.MissesOf.CopyTo(MissesOf, 0); Searches = old.Searches; _searching = old._searching;
        for (int k = 0; k < _slotOf.Length; k++) if (old._slotOf[k] >= 0 || old._hasMoved[k]) Place(k, -1);
        var plan = new List<(int Comes, int Leaves)>(); double Worth(int k) => _priority[k] + _dearness[k / _experts];
        for (int part = 0; part < _free.Length; part++)
            plan.AddRange(Enumerable.Range(0, _slotOf.Length).Where(k => _partOf[k / _experts] == part && _priority[k] > double.NegativeInfinity).OrderByDescending(Worth).ThenByDescending(k => k).Take(_free[part].Count).Select(k => (k, -1)));
        return plan.OrderByDescending(x => Worth(x.Comes)).ThenByDescending(x => x.Comes).ToArray();
    }

    /// <summary>
    /// Another number of slots for a part, where they are: more are free ones behind the last, fewer go from the end. Of all its experts those of most use stay: one in a slot that goes moves to the slot of one that is worth less. Returns these moves; the
    /// caller copies the slots before the memory goes, in any order (no slot is the source of one and the target of another). Not while a prompt is in a block.
    /// </summary>
    public (int From, int To)[] Resize(int part, int slots)
    {
        int first = _firstSlot[part], had = _has[part];
        if (slots < 1 || slots > _firstSlot[part + 1] - first) throw new ArgumentOutOfRangeException(nameof(slots), $"{slots} slots for part {part}, which can have 1 to {_firstSlot[part + 1] - first}");
        if (_walkBlock >= 0) throw new InvalidOperationException("a prompt is in a block");
        var moves = new List<(int From, int To)>(); var free = _free[part];
        if (slots < had)
        {
            var stay = new Stack<int>(free.Where(s => s < first + slots).OrderByDescending(s => s)); free.Clear();          // the lowest on top
            bool Less(int s, int t) => _slotPriority[s] != _slotPriority[t] ? _slotPriority[s] < _slotPriority[t] : _keyOf[s] < _keyOf[t];
            int Order(int s, int t) => s == t ? 0 : Less(s, t) ? -1 : 1;
            var goes = Enumerable.Range(first + slots, had - slots).Where(s => _keyOf[s] >= 0).ToList(); goes.Sort((s, t) => Order(t, s));           // the best first
            var worst = Enumerable.Range(first, slots).Where(s => _keyOf[s] >= 0).ToList(); worst.Sort(Order); int w = 0;
            foreach (int s in goes)
            {
                int key = _keyOf[s], to = stay.Count > 0 ? stay.Pop() : w < worst.Count && Less(worst[w], s) ? worst[w++] : -1;
                if (to >= 0)
                {
                    if (_keyOf[to] >= 0) Place(_keyOf[to], -1);
                    _keyOf[to] = key; _slotPriority[to] = _slotPriority[s]; moves.Add((s, to));
                }
                Place(key, to); _keyOf[s] = -1; _slotPriority[s] = 0;
            }
            foreach (int s in stay.OrderByDescending(s => s)) free.Push(s);
        }
        else if (slots > had)
        {
            var old = free.OrderByDescending(s => s).ToArray(); free.Clear();
            for (int s = first + slots - 1; s >= first + had; s--) free.Push(s);
            foreach (int s in old) free.Push(s);                                        // the lowest are filled first: what is at the end goes first
        }
        Slots += slots - had; _has[part] = slots;
        return moves.ToArray();
    }

    /// <summary>What comes into the free slots behind a <see cref="Resize"/> to more: the experts of most use so far that have none, for <see cref="Exchange"/>.</summary>
    public (int Comes, int Leaves)[] Refill()
    {
        var plan = new List<(int Comes, int Leaves)>(); double Worth(int k) => _priority[k] + _dearness[k / _experts];
        for (int part = 0; part < _free.Length; part++)
            if (_free[part].Count > 0)
                plan.AddRange(Enumerable.Range(0, _slotOf.Length).Where(k => _slotOf[k] < 0 && _partOf[k / _experts] == part && _priority[k] > double.NegativeInfinity).OrderByDescending(Worth).ThenByDescending(k => k).Take(_free[part].Count).Select(k => (k, -1)));
        return plan.OrderByDescending(x => Worth(x.Comes)).ThenByDescending(x => x.Comes).ToArray();
    }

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
    public void NextToken(int tokens = 1) => _token += tokens;

    /// <summary>The clock: tokens so far. Parts of a prompt that take turns set it to where each of them is.</summary>
    public long Token { get => _token; set => _token = value; }

    /// <summary>
    /// Fills the pool with a list of generally popular experts (<see cref="ExpertPopularity"/>): one byte for each block * experts + expert, 0 = never used. With <paramref name="uses"/> an expert counts as value / 255 of so many uses now, on top of what was
    /// counted so far (once: asked again before the clock moves, the list is not counted twice). With 0 what was counted so far is forgotten, and an expert counts as value / 255 of a use.
    /// Returns what has to come, the most popular first, until every part holds the most popular ones of its blocks, each with the expert that leaves for it (-1: a slot is free). <see cref="Exchange"/> does one of them; when the caller
    /// stops early, the rest just does not happen.
    /// </summary>
    public (int Comes, int Leaves)[] StartFrom(ReadOnlySpan<byte> popularity, double uses = 0)
    {
        if (popularity.Length != _slotOf.Length) throw new ArgumentException($"{popularity.Length} values, the pool is for {_blocks} blocks of {_experts} experts", nameof(popularity));
        EndPrompt();
        double now = _token / _halfLife; bool counted = uses > 0 && _listAt == _token; _listAt = uses > 0 ? _token : -1;
        for (int k = 0; k < popularity.Length; k++)
        {
            double old = uses > 0 ? _priority[k] : double.NegativeInfinity, more = popularity[k] == 0 || counted ? double.NegativeInfinity : now + Math.Log2(popularity[k] / 255.0 * (uses > 0 ? uses : 1));
            _priority[k] = double.IsNegativeInfinity(old) ? more : double.IsNegativeInfinity(more) ? old : Math.Max(old, more) + Math.Log2(1 + Math.Pow(2, -Math.Abs(old - more)));
            if (_slotOf[k] is >= 0 and int s) _slotPriority[s] = Worth(k);
        }
        double Worth(int k) => _priority[k] + _dearness[k / _experts];
        var plan = new List<(int Comes, int Leaves)>();
        for (int part = 0; part < _free.Length; part++)
        {
            // equal worth: the lower (block, expert) leaves first, as in FindVictims
            var order = Enumerable.Range(0, _slotOf.Length).Where(k => _partOf[k / _experts] == part && (_slotOf[k] >= 0 || _priority[k] > double.NegativeInfinity)).OrderByDescending(Worth).ThenByDescending(k => k).ToArray();
            int slots = _has[part], stays = Math.Min(slots, order.Count(k => _priority[k] > double.NegativeInfinity));
            var comes = order.Take(stays).Where(k => _slotOf[k] < 0).ToArray(); var leaves = order.Skip(stays).Where(k => _slotOf[k] >= 0).Reverse().ToArray();
            for (int i = 0, free = _free[part].Count; i < comes.Length; i++) plan.Add((comes[i], i < free ? -1 : leaves[i - free]));
        }
        return plan.OrderByDescending(x => Worth(x.Comes)).ThenByDescending(x => x.Comes).ToArray();
    }

    /// <summary>One exchange of <see cref="StartFrom"/>, in its order: the slot of the expert that comes. The caller uploads it, or calls <see cref="Forget"/>. No hit or miss is counted.</summary>
    public int Exchange((int Comes, int Leaves) x)
    {
        int s;
        if (x.Leaves < 0) s = _free[_partOf[x.Comes / _experts]].Pop(); else { s = _slotOf[x.Leaves]; Place(x.Leaves, -1); }
        _keyOf[s] = x.Comes; Place(x.Comes, s); _slotPriority[s] = _priority[x.Comes] + _dearness[x.Comes / _experts];
        return s;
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
        _walkBlock = walk ? block : -1; _walkAgain = again; _walkEnd = end / _halfLife;
        return Admit(block, experts, uses, tokens, slots, missed);
    }

    private int Admit(int block, ReadOnlySpan<int> experts, ReadOnlySpan<int> uses, int tokens, Span<int> slots, Span<bool> missed)
    {
        int n = experts.Length;
        if (n > SlotsFor(block)) throw new ArgumentException($"a step needs {n} experts at once, the pool has {SlotsFor(block)} slots for block {block}", nameof(experts));
        var free = _free[_partOf[block]];
        double now = _token / _halfLife;
        // m uses spread over the last `tokens` tokens count m times the mean of their decay
        double spread = tokens <= 1 ? 0 : Math.Log2(_halfLife / Math.Log(2) / tokens * (1 - Math.Pow(2, -tokens / _halfLife)));
        int misses = 0;
        for (int i = 0; i < n; i++)
        {
            int key = Key(block, experts[i]);
            double old = _priority[key], use = uses.IsEmpty ? now : now + spread + Math.Log2(uses[i]);
            _priority[key] = double.IsNegativeInfinity(old) ? use : Math.Max(old, use) + Math.Log2(1 + Math.Pow(2, -Math.Abs(old - use)));
            int s = _slotOf[key];
            slots[i] = s;
            missed[i] = s < 0;
            if (s < 0) misses++; else _slotPriority[s] = double.PositiveInfinity;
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
        for (int i = 0; i < n; i++) _slotPriority[slots[i]] = _walkBlock >= 0 ? double.PositiveInfinity : _priority[_keyOf[slots[i]]] + _dearness[block];      // a prompt's keep theirs until EndPrompt
        Hits += n - misses; Misses += misses; MissesOf[block] += misses;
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
            _keyOf[s] = key; Place(key, s); _slotPriority[s] = next == _walkBlock ? double.PositiveInfinity : _priority[key] + _dearness[next]; slots[done] = s;
        }
        return done;
    }

    /// <summary>All parts of the prompt are through the block and its uploads are sent: its experts may give up their slots again.</summary>
    public void EndPrompt()
    {
        if (_walkBlock < 0) return;
        for (int e = 0; e < _experts; e++) if (_slotOf[Key(_walkBlock, e)] is >= 0 and int s) _slotPriority[s] = _priority[Key(_walkBlock, e)] + _dearness[_walkBlock];
        _walkBlock = -1;
    }

    // Eviction order during a prompt's walk, smallest first. Every block needs most of its experts in every pass, so an expert's worth is the upload it saves at its next use, if it stays that long.
    private const double Ahead = 1e9, Often = 1.5;    // Often: a decayed count of 2.8, picked by one token in 16 at a half-life of 32
    private double WalkOrder(int slot)
    {
        double p = _slotPriority[slot];
        if (double.IsPositiveInfinity(p)) return p;
        int b = _keyOf[slot] / _experts, blocksUntil = (b - _walkBlock - 1 + _blocks) % _blocks;
        double far = (_dearness[b] > 0 ? 2 * _blocks : 0) - blocksUntil;
        if (_walkAgain) return far;
        // the last pass: behind the walk, what decoding will rarely ask for; then what is still ahead (one upload each, which can hide behind kernels); last what decoding asks for all the time
        return b > _walkBlock ? Ahead + far : p < _walkEnd + Often ? p : 2 * Ahead + p;
    }

    /// <summary>The expert is not on the device after all (its upload failed): frees its slot.</summary>
    public void Forget(int block, int expert)
    {
        int key = Key(block, expert), s = _slotOf[key];
        if (s < 0) return;
        Place(key, -1); _keyOf[s] = -1; _slotPriority[s] = 0;
        _free[_partOf[block]].Push(s);
    }

    // The `count` lowest-priority slots of a part, in one pass over it (ties: the lower (block, expert) first, so a run is reproducible). Only called with
    // no free slot left, so every slot holds an expert; this step's own experts sit at +infinity and `count` never reaches them (count + theirs <= SlotsFor).
    private int FindVictims(int count, int part)
    {
        long began = System.Diagnostics.Stopwatch.GetTimestamp();
        if (_victimSlot.Length < count) { _victimSlot = new int[count]; _victimPriority = new double[count]; }
        int found = 0;
        for (int s = _firstSlot[part]; s < _firstSlot[part] + _has[part]; s++)
        {
            if (_keyOf[s] < 0) continue;
            double p = _walkBlock < 0 ? _slotPriority[s] : WalkOrder(s);
            if (found == count && !Before(p, s, _victimPriority[count - 1], _victimSlot[count - 1])) continue;
            int at = found < count ? found++ : count - 1;
            while (at > 0 && Before(p, s, _victimPriority[at - 1], _victimSlot[at - 1]))
            {
                _victimPriority[at] = _victimPriority[at - 1]; _victimSlot[at] = _victimSlot[at - 1]; at--;
            }
            _victimPriority[at] = p; _victimSlot[at] = s;
        }
        Searches++; _searching += System.Diagnostics.Stopwatch.GetTimestamp() - began;
        return found;
    }

    /// <summary>How often a full pool was searched for the experts that leave, and how long that took (diagnostics: interpreted in a browser, a pass over thousands of slots is no small thing).</summary>
    public int Searches { get; private set; }
    public double SearchMs => _searching * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
    private long _searching;

    private bool Before(double p, int slot, double q, int other) => p < q || (p == q && _keyOf[slot] < _keyOf[other]);

    private int Key(int block, int expert)
    {
        if ((uint)block >= (uint)_blocks || (uint)expert >= (uint)_experts)
            throw new ArgumentOutOfRangeException(nameof(expert), $"block {block} of {_blocks}, expert {expert} of {_experts}");
        return block * _experts + expert;
    }
}
