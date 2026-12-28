using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Every way a router's numbers become a choice and weights (<see cref="ExpertScoring"/>), on the device and on the host, against a reference in double: softmax or sigmoids, brought back to a sum of one or not, with and without a
    /// number that is added for the choice only, with and without a factor of each expert, from all experts and from the best groups of them only. The added numbers are large enough to choose other experts, and in some tokens every sigmoid is so small that their sum is taken for the least one.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public Task ExpertRouter_ScoresByEveryRule() => RunTest(async accelerator =>
    {
        using var router = new ExpertRouter(accelerator); bool device = router.Supports(8, 2), cpu = accelerator.AcceleratorType == AcceleratorType.CPU; const float Scale = 1.25f; double worst = 0; int others = 0, least = 0, seen = 0, outside = 0;
        foreach (var (experts, topK, tokens) in cpu ? new[] { (6, 2, 4), (20, 4, 3) } : new[] { (6, 2, 4), (32, 4, 4), (128, 8, 3), (300, 16, 2) })
            for (int rule = 0; rule < 16; rule++)
                foreach (var (factors, groups, used) in new[] { (false, 0, 0), (true, 0, 0), (false, experts / 2, topK), (true, experts / 2, (topK + 1) / 2), (true, 2, 1) })
                {
                    var scoring = (ExpertScoring)rule; bool ofAll = scoring.HasFlag(ExpertScoring.ShareOfAll), sigmoid = scoring.HasFlag(ExpertScoring.Sigmoid), biased = scoring.HasFlag(ExpertScoring.Biased), any = scoring.HasFlag(ExpertScoring.AnySum); if (biased && !factors || any && (ofAll || !sigmoid)) continue;
                    var rng = new Random(experts * 100 + rule); string at = $"{topK} of {experts}, {scoring}{(factors ? ", factors" : "")}{(groups > 1 ? $", {used} of {groups} groups" : "")}"; seen++;
                    var logits = new float[tokens * experts]; for (int i = 0; i < logits.Length; i++) logits[i] = (float)(rng.NextDouble() * 6 - 3) - (i / experts == 1 ? 18f : 0f);        // the second token: sigmoids of at most 3e-7
                    float[]? ofExpert = null; if (factors) { ofExpert = new float[3 * experts]; for (int e = 0; e < experts; e++) { ofExpert[3 * e] = (float)(rng.NextDouble() - 0.5); ofExpert[3 * e + 1] = 0.5f + (float)rng.NextDouble(); ofExpert[3 * e + 2] = 2f + e; } }
                    var picks = new int[tokens][]; var weights = new double[tokens][];
                    for (int t = 0; t < tokens; t++)
                    {
                        var own = logits.Skip(t * experts).Take(experts).Select(v => (double)v).ToArray(); double all = own.Sum(Math.Exp);
                        double Probability(int e) => sigmoid ? 1 / (1 + Math.Exp(-own[e])) : Math.Exp(own[e]) / all;
                        double Of(int e) => Probability(e) + (biased ? ofExpert![3 * e] : 0); int each = groups > 1 ? experts / groups : experts;
                        var inside = groups > 1 ? Enumerable.Range(0, groups).OrderByDescending(g => Enumerable.Range(g * each, each).Select(Of).OrderDescending().Take(2).Sum()).Take(used).ToHashSet() : new HashSet<int> { 0 };
                        int[] Best(bool with, bool anywhere = false) => Enumerable.Range(0, experts).Where(e => anywhere || inside.Contains(e / each)).OrderByDescending(e => with ? Of(e) : own[e]).Take(topK).Order().ToArray();
                        picks[t] = Best(biased); if (groups > 1 && !picks[t].SequenceEqual(Best(biased, true))) outside++; if (biased && !picks[t].SequenceEqual(Best(false))) others++;
                        double sum = picks[t].Sum(Probability); if (ofAll) sum = 1; else if (sigmoid && !any && sum < ExpertRouter.LeastSum) { sum = ExpertRouter.LeastSum; least++; }
                        weights[t] = picks[t].Select(e => Probability(e) / sum * (ofExpert?[3 * e + 1] ?? 1f)).ToArray();
                    }
                    void Check(string who, int t, int[] sel, float[] w, double scale)
                    {
                        if (!sel.SequenceEqual(picks[t])) throw new Exception($"{at}, {who}, token {t}: experts {string.Join(" ", sel)}, expected {string.Join(" ", picks[t])}");
                        for (int i = 0; i < topK; i++) { double off = Math.Abs(w[i] - weights[t][i] * scale) / Math.Max(1e-3, weights[t].Max() * scale); worst = Math.Max(worst, off); if (!(off < 2e-5)) throw new Exception($"{at}, {who}, token {t}, expert {sel[i]}: weight {w[i]:G9}, expected {weights[t][i] * scale:G9}"); }
                    }
                    for (int t = 0; t < tokens; t++)
                    {
                        var sel = new int[topK]; var w = new float[topK]; MoEOperator.Choose(logits.AsSpan(t * experts, experts), sel, w, scoring, ofExpert, groups, used); System.Array.Sort(sel, w); Check("host", t, sel, w, 1);
                    }
                    if (!device) continue;
                    using var given = accelerator.Allocate1D(logits); using var numbers = ofExpert == null ? null : accelerator.Allocate1D(ofExpert); using var places = accelerator.Allocate1D(new int[ExpertRouter.PlaceInts(1, experts)]);
                    var first = new uint[ExpertRouter.StepInts(1, tokens, topK)]; first[0] = ExpertRouter.NothingMissing; using var step = accelerator.Allocate1D(first);
                    using var plan = accelerator.Allocate1D<int>((FusedDequantMatMul.ExpertDownPlanInts + FusedDequantMatMul.ExpertGateUpPlanInts) * tokens * topK);
                    router.Route(given.View, places.View, step.View, plan.View, 0, tokens, experts, topK, Scale, scoring, numbers?.View, groups, used); var got = await step.CopyToHostAsync<uint>(); var planned = await plan.CopyToHostAsync<int>();
                    if (got[0] != ExpertRouter.NothingMissing) throw new Exception($"{at}: the step stops at block {got[0]}");
                    for (int t = 0; t < tokens; t++)
                    {
                        var row = got.AsSpan(ExpertRouter.StepAt(0, t, tokens, topK), 2 * topK).ToArray(); Check("device", t, row.Take(topK).Select(e => (int)e).ToArray(), row.Skip(topK).Select(BitConverter.UInt32BitsToSingle).ToArray(), Scale);
                        for (int i = 0; i < topK; i++) { float by = BitConverter.Int32BitsToSingle(planned[6 * tokens * topK + t * topK + i]), want = ofExpert == null ? 1f : 2f + picks[t][i]; if (by != want) throw new Exception($"{at}, token {t}: the gate and up products of expert {picks[t][i]} are multiplied by {by}, expected {want}"); }
                    }
                }
        if (others < 8 || least < 4 || outside < 20) throw new Exception($"a bias chose others {others} times, the groups {outside} times, the least sum counted {least} times: this proves too little");
        Console.WriteLine($"[ExpertScoring] {accelerator.AcceleratorType}: {seen} rules and sizes{(device ? "" : ", host only")}, largest error of a weight {worst:E1}");
    });
}
