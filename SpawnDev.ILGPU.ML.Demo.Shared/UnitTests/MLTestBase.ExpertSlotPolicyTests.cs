using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The expert cache's slot policy on a real Qwen4 routing trace (250 tokens x 40 blocks x top 8 of 256: the first 250 tokens of Lore's 2,000-token
    /// NV1080 trace, one byte an expert id). Two checks: (1) a hit must find ITS expert in the slot it is given (a shadow copy of the slots is filled
    /// only on a reported miss, as the real upload is), and the experts of one step get different slots; (2) the miss counts equal the simulator that
    /// chose the policy (tools/qwen4exp-ref/sim_expert_cache.py, lrfu-32, no warm-up). LRU misses 51,767 / 33,656 / 13,334, so another policy fails (2).
    /// </summary>
    [TestMethod]
    public async Task ExpertSlotPolicy_RealTrace_MatchesTheSimulator()
    {
        const int T = 250, L = 40, K = 8, Experts = 256;
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var trace = await http.GetByteArrayAsync("test-models/qwen4-routing-250x40x8.bin");
        if (trace.Length != T * L * K) throw new Exception($"trace fixture has {trace.Length} bytes, expected {T * L * K}");

        foreach (var (slotCount, expectedMisses) in new[] { (400, 49585), (1000, 33130), (2925, 13071) })
        {
            var policy = new ExpertSlotPolicy(L, Experts, slotCount);
            var held = new int[slotCount];                      // what an upload would have put in each slot
            Array.Fill(held, -1);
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

    /// <summary>Slots given ahead of use (<see cref="ExpertSlotPolicy.Reserve"/>): free ones first, then those of the least wanted experts, never one that this token used, also right after a prompt
    /// has filled the pool; no hit or miss is counted; and a wrong guess is evicted before an expert that was used since.</summary>
    [TestMethod]
    public Task ExpertSlotPolicy_Reserve_TakesOnlyWhatIsLessWanted()
    {
        static string S(IEnumerable<int> x) => string.Join(",", x);
        var policy = new ExpertSlotPolicy(blocks: 2, experts: 16, slots: 6, halfLifeTokens: 4);
        var slots = new int[4]; var missed = new bool[4]; var chosen = new int[4]; var given = new int[4];
        policy.Admit(0, new[] { 1, 2, 3, 4 }, slots, missed);
        // two free slots, everything else used just now: two guesses fit, the third does not
        int n = policy.Reserve(1, new[] { 5, 6, 7 }, chosen.AsSpan(0, 3), given.AsSpan(0, 3));
        if (n != 2 || chosen[0] != 5 || chosen[1] != 6 || slots.Contains(given[0]) || slots.Contains(given[1])) throw new Exception($"free slots: {n} given, experts {S(chosen)}, slots {S(given)}, in use {S(slots)}");
        if (policy.Hits != 0 || policy.Misses != 4) throw new Exception($"{policy.Hits} hits and {policy.Misses} misses: a guess was counted");
        // right: a hit in the slot it was given; experts already there are skipped
        int five = policy.SlotOf(1, 5);
        if (policy.Admit(1, new[] { 5 }, slots, missed) != 0 || slots[0] != five) throw new Exception("a guess that was right is a miss");
        // 12 tokens later 1..4 and 6 are old. 1 and 2 run now, so the guesses may take the slots of 3, 4 and 6 only, and not of 5
        for (int t = 0; t < 12; t++) policy.NextToken();
        policy.Admit(1, new[] { 5 }, slots, missed);
        policy.Admit(0, new[] { 1, 2 }, slots, missed);
        n = policy.Reserve(1, new[] { 5, 8, 9, 10, 11 }, chosen, given);
        if (n != 3 || S(chosen.Take(3)) != "8,9,10") throw new Exception($"{n} given to {S(chosen)}, expected three: 8,9,10");
        if (policy.SlotOf(0, 1) < 0 || policy.SlotOf(0, 2) < 0 || policy.SlotOf(1, 5) < 0) throw new Exception("a guess took the slot of an expert in use");
        if (policy.SlotOf(0, 3) >= 0 || policy.SlotOf(0, 4) >= 0 || policy.SlotOf(1, 6) >= 0) throw new Exception("an old expert kept its slot");
        // all wrong: the next three misses go into exactly these slots
        var wrong = given.Take(3).Order().ToArray();
        if (policy.Admit(0, new[] { 12, 13, 14 }, slots, missed) != 3 || !slots.Take(3).Order().SequenceEqual(wrong)) throw new Exception($"misses went into slots {S(slots.Take(3))}, the wrong guesses hold {S(wrong)}");

        // a prompt of two tokens has just filled the pool. The next token runs 0 and 3: a guess may take the slots of what the prompt used once, 1 and 2, but not of 0 (used now) nor of 3, 4, 5 (used twice)
        var full = new ExpertSlotPolicy(blocks: 2, experts: 16, slots: 6, halfLifeTokens: 4);
        full.NextToken(2);
        full.AdmitPrompt(0, new[] { 0, 1, 2, 3, 4, 5 }, new[] { 1, 1, 1, 2, 2, 2 }, 2, full.Token, false, false, new int[6], new bool[6]);
        full.NextToken();
        full.Admit(0, new[] { 0, 3 }, slots, missed);
        n = full.Reserve(1, new[] { 7, 8, 9, 10 }, chosen, given);
        var there = Enumerable.Range(0, 6).Where(e => full.SlotOf(0, e) >= 0).ToArray();
        if (n != 2 || S(there) != "0,3,4,5") throw new Exception($"after a prompt: {n} guesses got a slot, expected 2; of the prompt's experts {S(there)} are there, expected 0,3,4,5");
        return Task.CompletedTask;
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
}
