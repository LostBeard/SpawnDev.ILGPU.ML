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

    /// <summary>Slots given ahead of use (<see cref="ExpertSlotPolicy.Reserve"/>): free ones first, then only those of experts less wanted than a use one half-life ago,
    /// never those of the step that is running; no hit or miss is counted; and a wrong guess is evicted before an expert that was used since.</summary>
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
