using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The expert cache's slot policy on a real Qwen4 routing trace (250 tokens x 40 blocks x top 8 of 256: the first 250 tokens of Lore's 2,000-token
    /// NV1080 trace, one byte an expert id). Two checks: (1) a hit must find ITS expert in the slot it is given (a shadow copy of the slots is filled
    /// only on a reported miss, as the real upload is), and the experts of one step get different slots; (2) the miss counts equal the simulator that
    /// chose the policy (tools/qwen4exp-ref/sim_expert_cache.py, lrfu-32, no warm-up). LRU misses 51,767 / 33,656 / 13,334, so another policy fails (2). Then the same with a pool that begins with a list of popular
    /// experts (a made-up one; tools/qwen4exp-ref/expert_list.py policy TRACE pattern), and filled at token 100 of an own clock.
    /// </summary>
    [TestMethod]
    public async Task ExpertSlotPolicy_RealTrace_MatchesTheSimulator()
    {
        const int T = 250, L = 40, K = 8, Experts = 256;
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var trace = await http.GetByteArrayAsync("test-models/qwen4-routing-250x40x8.bin");
        if (trace.Length != T * L * K) throw new Exception($"trace fixture has {trace.Length} bytes, expected {T * L * K}");

        var pattern = Enumerable.Range(0, L * Experts).Select(k => (byte)(k * 37 % 251)).ToArray();
        foreach (var (slotCount, list, expectedMisses) in new[] { (400, false, 49585), (1000, false, 33130), (2925, false, 13071), (400, true, 49614), (2925, true, 12636) })
        {
            var policy = new ExpertSlotPolicy(L, Experts, slotCount);
            var held = new int[slotCount];                      // what an upload would have put in each slot
            Array.Fill(held, -1);
            if (list) { policy.NextToken(100); foreach (var x in policy.StartFrom(pattern)) held[policy.Exchange(x)] = x.Comes; if (held.Contains(-1)) throw new Exception($"{held.Count(h => h < 0)} of {slotCount} slots are empty after the start from a list"); }
            var ids = new int[K]; var slots = new int[K]; var missed = new bool[K];
            long misses = 0;
            for (int t = 0; t < T; t++)
            {
                for (int l = 0; l < L; l++)
                {
                    for (int i = 0; i < K; i++) ids[i] = trace[(t * L + l) * K + i];
                    int m = policy.Admit(l, ids, slots, missed), counted = 0;
                    for (int i = 0; i < K; i++) if (missed[i]) { held[slots[i]] = l * Experts + ids[i]; counted++; }
                    if (m != counted) throw new Exception($"{slotCount} slots, token {t} block {l}: Admit returned {m} misses and flagged {counted}");
                    misses += m;
                    // after every upload of the step: two experts sharing a slot, or a hit on a slot since given away, shows here
                    for (int i = 0; i < K; i++)
                        if (held[slots[i]] != l * Experts + ids[i])
                            throw new Exception($"{slotCount} slots, token {t} block {l}: expert {ids[i]} was given slot {slots[i]}, which holds "
                                + $"block {held[slots[i]] / Experts} expert {held[slots[i]] % Experts}");
                }
                policy.NextToken();
            }
            if (misses != policy.Misses || misses + policy.Hits != trace.Length)
                throw new Exception($"{slotCount} slots: counted {misses} misses, the policy reports {policy.Misses} misses + {policy.Hits} hits");
            if (misses != expectedMisses) throw new Exception($"{slotCount} slots: {misses} misses, the simulator has {expectedMisses}");
        }
    }

    /// <summary>
    /// A pool in two parts on the real trace is two pools side by side: every block hits and misses as in a pool of its own part's slots, at the same slot (the second part's are numbered behind the first's).
    /// The parts have different sizes and the blocks are mixed, so a victim, a free slot or a count taken from the other part shows.
    /// </summary>
    [TestMethod]
    public async Task ExpertSlotPolicy_TwoParts_AreTwoPools()
    {
        const int L = 40, K = 8, Experts = 256, First = 600, Second = 1300, T = 120;
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var trace = await http.GetByteArrayAsync("test-models/qwen4-routing-250x40x8.bin");
        var partOf = Enumerable.Range(0, L).Select(b => b % 3 == 1 ? 0 : 1).ToArray();
        var both = new ExpertSlotPolicy(Experts, partOf, new[] { First, Second }); var alone = new[] { new ExpertSlotPolicy(L, Experts, First), new ExpertSlotPolicy(L, Experts, Second) };
        if (both.Slots != First + Second || both.SlotsFor(1) != First || both.SlotsFor(0) != Second) throw new Exception($"{both.Slots} slots, {both.SlotsFor(1)} for block 1, {both.SlotsFor(0)} for block 0");
        var ids = new int[K]; var slots = new int[K]; var missed = new bool[K]; var wantSlots = new int[K]; var wantMissed = new bool[K];
        for (int t = 0; t < T; t++)
        {
            for (int l = 0; l < L; l++)
            {
                for (int i = 0; i < K; i++) ids[i] = trace[(t * L + l) * K + i];
                both.Admit(l, ids, slots, missed); alone[partOf[l]].Admit(l, ids, wantSlots, wantMissed);
                for (int i = 0; i < K; i++)
                    if (missed[i] != wantMissed[i] || slots[i] != wantSlots[i] + partOf[l] * First)
                        throw new Exception($"token {t} block {l} expert {ids[i]}: slot {slots[i]}{(missed[i] ? ", missed" : "")}; in a pool of its own {wantSlots[i]}{(wantMissed[i] ? ", missed" : "")}");
            }
            foreach (int l in new[] { 0, 1 }) { int failed = trace[(t * L + l) * K]; both.Forget(l, failed); alone[partOf[l]].Forget(l, failed); }        // a failed upload in either part: the slot is free there
            both.NextToken(); foreach (var p in alone) p.NextToken();
        }
        if (alone.Any(p => p.Misses <= p.Slots)) throw new Exception("a part never evicted");
    }

    /// <summary>
    /// A prompt in parts walks all blocks in circles (<see cref="ExpertSlotPolicy.AdmitPrompt"/>). 6 blocks of 8 experts, all needed in every pass, 32 slots: evicting the least recently used one misses
    /// everything in every pass; what is needed last must go instead. Blocks that are dear to bring back stay once they are there. After the last pass the experts used most are on the device,
    /// of every block. An upload ahead takes nothing from the running block or from one ahead, and what one part of the prompt needed in a block stays until all parts are through it.
    /// </summary>
    [TestMethod]
    public Task ExpertSlotPolicy_PromptWalk_EvictsWhatIsNeededLast()
    {
        const int Blocks = 6, Experts = 8, Slots = 32, Tokens = 64;
        var all = Enumerable.Range(0, Experts).ToArray(); var uses = all.Select(e => e < 3 ? 40 : 1).ToArray();
        var slots = new int[Experts]; var missed = new bool[Experts];
        int Pass(ExpertSlotPolicy p, bool again, int from = 0)
        {
            int misses = 0;
            p.NextToken(Tokens);
            for (int b = 0; b < Blocks; b++)
            {
                int m = p.AdmitPrompt(b, all, uses, Tokens, p.Token, again, walk: true, slots, missed);
                if (slots.Distinct().Count() != Experts || all.Any(e => p.SlotOf(b, e) != slots[e])) throw new Exception($"block {b}: slots {string.Join(",", slots)}");
                p.EndPrompt();
                if (b >= from) misses += m;
            }
            return misses;
        }
        var lru = new ExpertSlotPolicy(Blocks, Experts, Slots); int lruMisses = 0;
        for (int t = 0; t < 3; t++) { lru.NextToken(Tokens); for (int b = 0; b < Blocks; b++) lruMisses += lru.Admit(b, all, slots, missed); }
        if (lruMisses != 3 * Blocks * Experts) throw new Exception($"least recently used: {lruMisses} misses, this test expects all {3 * Blocks * Experts}");

        var walk = new ExpertSlotPolicy(Blocks, Experts, Slots);
        int first = Pass(walk, true), second = Pass(walk, true), third = Pass(walk, true);
        // 32 slots hold 4 of 6 blocks; one of them has to turn over, so at best 2 to 3 blocks come back in each pass
        if (first != Blocks * Experts || second > 3 * Experts || third > 3 * Experts) throw new Exception($"misses a pass: {first}, {second}, {third}");
        Pass(walk, false);
        for (int b = 0; b < Blocks; b++) for (int e = 0; e < 3; e++) if (walk.SlotOf(b, e) < 0) throw new Exception($"after the last pass: block {b}'s expert {e}, picked by 40 of {Tokens} tokens, is not on the device");

        var dear = new ExpertSlotPolicy(Blocks, Experts, Slots); dear.SetDearness(4, 1); dear.SetDearness(5, 1);
        Pass(dear, true);
        for (int t = 0; t < 2; t++) if (Pass(dear, true, from: 4) is > 0 and int m) throw new Exception($"{m} experts of the dear blocks were evicted while cheap ones were there");

        // ahead: block 3 runs, 4 is next. Behind it lie 0..2
        var ahead = new ExpertSlotPolicy(Blocks, Experts, Slots); ahead.NextToken(Tokens);
        foreach (int b in new[] { 5, 0, 1 }) { ahead.AdmitPrompt(b, all, uses, Tokens, ahead.Token, true, true, slots, missed); ahead.EndPrompt(); }
        ahead.AdmitPrompt(3, all, uses, Tokens, ahead.Token, true, true, slots, missed);
        var chosen = new int[Experts]; var given = new int[Experts];
        int n = ahead.ReservePrompt(4, all, chosen, given);
        if (n == 0 || all.Any(e => ahead.SlotOf(3, e) < 0) || all.Any(e => ahead.SlotOf(5, e) < 0)) throw new Exception($"{n} sent ahead, block 3 has {all.Count(e => ahead.SlotOf(3, e) >= 0)} experts left, block 5 {all.Count(e => ahead.SlotOf(5, e) >= 0)}");
        for (int i = 0; i < n; i++) if (ahead.SlotOf(4, chosen[i]) != given[i]) throw new Exception($"expert {chosen[i]} was given slot {given[i]} and has {ahead.SlotOf(4, chosen[i])}");

        // a short prompt holds none of the running block's slots, so nothing may be sent ahead into them
        var brief = new ExpertSlotPolicy(Blocks, Experts, Slots); brief.NextToken(1);
        for (int b = 0; b < 4; b++) { brief.AdmitPrompt(b, all, uses, Tokens, brief.Token, false, true, slots, missed); brief.EndPrompt(); }
        brief.AdmitPrompt(4, all.AsSpan(0, 2), new[] { 1, 1 }, 2, brief.Token, false, false, slots.AsSpan(0, 2), missed.AsSpan(0, 2));
        if (brief.ReservePrompt(5, all, chosen, given) is > 0 and int taken) throw new Exception($"a short prompt gave {taken} slots to the next block");

        // two parts in block 2: what the first one needed, and what was sent for the second, stays while the second takes 16 more slots; after EndPrompt it may go
        var held = new ExpertSlotPolicy(Blocks, 16, Slots); held.NextToken(Tokens); held.Token = 10;
        int[] early = { 0, 1, 2, 3 }, late = { 4, 5, 6, 7 }, many = Enumerable.Range(0, 16).ToArray(), few = { 1, 1, 1, 1 };
        void Part(int block, int[] experts) => held.AdmitPrompt(block, experts, experts.Select(_ => 1).ToArray(), Tokens, 100, false, true, new int[experts.Length], new bool[experts.Length]);
        Part(0, many); Part(1, many); Part(2, early);
        int rest = held.ReservePrompt(2, many.AsSpan(0, 8), new int[16], new int[16]);
        int next = held.ReservePrompt(3, many, new int[16], new int[16]);
        Part(2, late);
        if (rest != 4 || next != 16 || many.Take(8).Any(e => held.SlotOf(2, e) < 0)) throw new Exception($"{rest} of 4 sent for the later part, {next} of 16 for the next block, {many.Take(8).Count(e => held.SlotOf(2, e) >= 0)} of the block's 8 are there");
        Part(3, many); Part(4, many);
        if (many.Take(8).Count(e => held.SlotOf(2, e) >= 0) == 8) throw new Exception("the experts of a block the prompt has left keep their slots");
        return Task.CompletedTask;
    }

    /// <summary>A step of several tokens counts how many of them picked an expert: the one picked once goes before the ones picked by most.</summary>
    [TestMethod]
    public Task ExpertSlotPolicy_StepOfSeveralTokens_CountsUses()
    {
        var policy = new ExpertSlotPolicy(blocks: 1, experts: 8, slots: 4);
        var slots = new int[4]; var missed = new bool[4];
        policy.NextToken(4);
        if (policy.Admit(0, new[] { 0, 1, 2 }, slots, missed, new[] { 4, 1, 2 }, tokens: 4) != 3) throw new Exception("an empty pool must miss all three");
        foreach (var (expert, goes) in new[] { (5, -1), (6, 1), (7, 6) })              // the free slot, then expert 1 (one use), then 6 (one use, a token ago) before expert 2 (two, longer ago)
        {
            policy.NextToken();
            var before = Enumerable.Range(0, 8).Where(e => policy.SlotOf(0, e) >= 0).ToArray();
            policy.Admit(0, new[] { 5, expert }.Distinct().ToArray(), slots, missed);
            var gone = before.Where(e => policy.SlotOf(0, e) < 0).ToArray();
            if (!gone.SequenceEqual(goes < 0 ? Array.Empty<int>() : new[] { goes })) throw new Exception($"expert {expert} took the slot of [{string.Join(", ", gone)}], expected {goes}");
        }
        return Task.CompletedTask;
    }

    /// <summary>A failed upload (<see cref="ExpertSlotPolicy.Forget"/>) must be a miss again the next time, and its slot reused before anything is evicted;
    /// a step with more experts than slots is refused.</summary>
    [TestMethod]
    public Task ExpertSlotPolicy_ForgetAndTooSmallPool()
    {
        var policy = new ExpertSlotPolicy(blocks: 2, experts: 8, slots: 4);
        var slots = new int[4]; var missed = new bool[4];
        policy.Admit(0, new[] { 1, 2, 3, 4 }, slots, missed);
        int freed = slots[1];
        policy.Forget(0, 2);
        if (policy.SlotOf(0, 2) != -1) throw new Exception("a forgotten expert still has a slot");
        int m = policy.Admit(0, new[] { 1, 2, 3, 4 }, slots, missed);
        if (m != 1 || !missed[1] || slots[1] != freed) throw new Exception($"after Forget(2): {m} misses, slot {slots[1]} (freed {freed})");
        m = policy.Admit(1, new[] { 1, 2, 3, 4 }, slots, missed);
        if (m != 4 || slots.Distinct().Count() != 4) throw new Exception($"another block's experts with the same ids: {m} misses, slots {string.Join(",", slots)}");
        try { policy.Admit(0, new[] { 0, 1, 2, 3, 4 }, new int[5], new bool[5]); }
        catch (ArgumentException) { return Task.CompletedTask; }
        throw new Exception("5 experts in a 4-slot pool were accepted");
    }

    /// <summary>
    /// A pool whose parts get more and fewer slots while it is used (<see cref="ExpertSlotPolicy.Resize"/>). Beside it a memory that knows which expert lies in each slot, written only as the policy says: every expert it calls resident has to lie where it says,
    /// within the slots there are, and when slots go, the experts of most use stay.
    /// </summary>
    [TestMethod]
    public Task ExpertSlotPolicy_Resize_KeepsTheMostUsed_InTheirPlaces()
    {
        const int Blocks = 5, Experts = 16, K = 4; int[] partOf = { 0, 0, 1, 0, 1 }, most = { 40, 30 }, has = { 20, 12 };
        var policy = new ExpertSlotPolicy(Experts, partOf, has, 8, most); policy.SetDearness(3, 1); var memory = new int[70]; Array.Fill(memory, -1); var random = new Random(5); var slots = new int[K]; var missed = new bool[K]; int moved = 0, left = 0;
        var uses = new List<long>[Blocks * Experts]; for (int k = 0; k < uses.Length; k++) uses[k] = new();
        double Worth(int k) => uses[k].Sum(t => Math.Pow(2, t / 8.0)) * (k / Experts == 3 ? 2 : 1);
        int[] Here(int part) => Enumerable.Range(0, uses.Length).Where(k => partOf[k / Experts] == part && policy.SlotOf(k / Experts, k % Experts) >= 0).ToArray();
        void Check(string when)
        {
            foreach (int part in new[] { 0, 1 })
            {
                int first = part == 0 ? 0 : most[0]; if (policy.SlotsFor(part == 0 ? 0 : 2) != has[part] || policy.Slots != has.Sum()) throw new Exception($"{when}: {policy.Slots} slots");
                foreach (int k in Here(part)) { int s = policy.SlotOf(k / Experts, k % Experts); if (s < first || s >= first + has[part] || memory[s] != k) throw new Exception($"{when}: expert {k} in slot {s} of {first} + {has[part]}, where {memory[s]} lies"); }
            }
        }
        for (int token = 0; token < 400; token++)
        {
            policy.NextToken();
            for (int b = 0; b < Blocks; b++)
            {
                var picked = Enumerable.Range(0, Experts).OrderBy(e => random.NextDouble() * (1 + e)).Take(K).ToArray(); policy.Admit(b, picked, slots, missed);
                for (int i = 0; i < K; i++) { int k = b * Experts + picked[i]; if (missed[i]) memory[slots[i]] = k; uses[k].Add(token + 1); }
            }
            Check($"token {token}"); if (token % 5 != 4) continue;
            int p = random.Next(2), to = random.Next(K, most[p] + 1); var before = Here(p); policy.TakeMoved(); var moves = policy.Resize(p, to);
            var was = (int[])memory.Clone(); foreach (var (from, target) in moves) memory[target] = was[from]; int end = (p == 0 ? 0 : most[0]) + to; for (int s = end; s < (p == 0 ? most[0] : 70); s++) memory[s] = -1;
            has[p] = to; Check($"token {token}, part {p} of {to}"); moved += moves.Length; var after = Here(p); left += before.Length - after.Length;
            if (after.Length != Math.Min(before.Length, to)) throw new Exception($"{after.Length} of {before.Length} experts stayed in {to} slots");
            var gone = before.Except(after).ToArray(); if (gone.Length > 0 && gone.Max(Worth) > after.Min(Worth) * (1 + 1e-9)) throw new Exception($"token {token}: an expert worth {gone.Max(Worth)} went, one worth {after.Min(Worth)} stayed");
            if (!policy.TakeMoved().ToHashSet().IsSupersetOf(gone)) throw new Exception("an expert went without a word");
        }
        if (moved < 50 || left < 50) throw new Exception($"{moved} moves, {left} left: too few to say anything");
        foreach (int wrong in new[] { 0, most[1] + 1 }) try { policy.Resize(1, wrong); throw new Exception($"{wrong} slots were taken"); } catch (ArgumentOutOfRangeException) { }
        return Task.CompletedTask;
    }
}
