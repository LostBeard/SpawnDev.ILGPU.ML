using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>How the numbers of a router become the choice of the experts and their weights.</summary>
[Flags]
public enum ExpertScoring
{
    /// <summary>The largest numbers are chosen, their weights are the softmax over the chosen ones (which is the softmax over all, brought back to a sum of one).</summary>
    Softmax = 0,
    /// <summary>The weights are not brought back to a sum of one: each expert's share among all.</summary>
    ShareOfAll = 1,
    /// <summary>Each expert's own sigmoid in the place of the softmax.</summary>
    Sigmoid = 2,
    /// <summary>A number of each expert is added to its probability for the choice, and not for the weight.</summary>
    Biased = 4,
    /// <summary>With <see cref="Sigmoid"/>: the sum of the chosen ones counts as it is, however small (Inkling 2). Without it <see cref="ExpertRouter.LeastSum"/> is the least.</summary>
    AnySum = 8,
}

/// <summary>
/// A mixture-of-experts router on the device: from the router's logits to the plan of the expert products (<see cref="FusedDequantMatMul.ExpertsGateUp"/> and
/// <see cref="FusedDequantMatMul.ExpertsDown"/>), without the host. In a browser a question to the card costs about 3 ms however small it is, and one in every block is more than 100 ms a token.
/// A table (<see cref="PlaceInts"/>) says where each expert lies: always the same place when all of them are on the device, a changing one or none when an <see cref="ExpertStore"/> holds them. A block that picks one that is not there writes its number into
/// the step's first word, and nothing computed from this block's plan on may be used; the host brings the expert and goes on from this block's router.
/// </summary>
/// <remarks>
/// The step buffer (<see cref="StepInts"/>): word 0 = the first block with a missing expert, -1 (<see cref="NothingMissing"/>) when there is none. Then for every block and every token the
/// chosen experts in rising order and, behind them, the bits of their weights. The host sets word 0 back before every start.
/// </remarks>
public sealed class ExpertRouter : IDisposable
{
    /// <summary>The most experts of a block and the most of them a token uses.</summary>
    public const int MaxExperts = 512, MaxTopK = 16;
    /// <summary>Ints of an expert in the table of places: where its gate, up and down matrices begin.</summary>
    public const int PlacesOfExpert = 3;
    /// <summary>An expert's own numbers: what is added to its probability for the choice, what its output is multiplied by, and what its gate and up products are multiplied by before the activation.</summary>
    public const int NumbersOfExpert = 3;
    /// <summary>The least the sum of the chosen sigmoids is taken for (the smallest normal half: llama.cpp's build_moe_ffn).</summary>
    internal const float LeastSum = 6.103515625e-5f, NoSum = 1e-20f;       // the second: what is added where any sum counts
    /// <summary>Word 0 of the step while every expert was found: -1, the largest uint, so that Atomic.Min keeps the first block.</summary>
    public const uint NothingMissing = uint.MaxValue;

    /// <summary>Ints of the table of places: for every block, for every expert <see cref="PlacesOfExpert"/> ints, in units of <see cref="FusedDequantMatMul.ExpertUnit"/> bytes from the start of the
    /// buffer the products read, or -1 for an expert that is not on the device.</summary>
    public static int PlaceInts(int blocks, int experts) => blocks * experts * PlacesOfExpert;
    /// <summary>Ints of the step buffer for steps of up to <paramref name="tokens"/> tokens.</summary>
    public static int StepInts(int blocks, int tokens, int topK) => 1 + 2 * blocks * tokens * topK;
    /// <summary>Where a token's experts begin in the step buffer of a step of <paramref name="tokens"/> tokens; its weights follow after topK ints.</summary>
    public static int StepAt(int block, int token, int tokens, int topK) => 1 + 2 * topK * (block * tokens + token);

    private readonly Accelerator _accelerator;
    private readonly int _threads;
    private MemoryBuffer1D<float, Stride1D.Dense>? _neutral;          // nothing added, everything times one
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
        int, int, int, int, int, float, int, int, int>? _route;

    public ExpertRouter(Accelerator accelerator)
    {
        _accelerator = accelerator;
        _threads = Math.Min(256, (int)accelerator.MaxGroupSize.X);
    }

    /// <summary>Not on WebGL (no shared memory) and not on Wasm, where the expert products have no plan either.</summary>
    public bool Supports(int experts, int topK) => _accelerator.AcceleratorType is not (AcceleratorType.WebGL or AcceleratorType.Wasm) && experts <= MaxExperts && topK <= MaxTopK && topK <= experts;

    /// <summary>
    /// <paramref name="logits"/> [tokens, experts] -> each token's <paramref name="topK"/> largest (equal ones: the lower index), their weights by <paramref name="scoring"/> times <paramref name="weightScale"/>, and the
    /// plan for tokens x topK pairs: first ExpertsDown's, behind it ExpertsGateUp's. A pair's row in act is token * topK + its place among the token's experts, in rising order.
    /// <paramref name="ofExpert"/>: <see cref="NumbersOfExpert"/> numbers for each expert, or null (nothing added, all times one).
    /// With <paramref name="groups"/> &gt; 1 the experts stand in that many groups of equal size, one behind the other, and only those of the <paramref name="groupsUsed"/> best groups can be chosen: a group is as good as its two best experts
    /// together, by probability plus bias (DeepSeek 3, Ling 3). The plan of a block with a missing expert points at place 0 for it, inside the pool. A logit that is not a number stops the step too: its token's experts are written as -1.
    /// </summary>
    public void Route(ArrayView1D<float, Stride1D.Dense> logits, ArrayView1D<int, Stride1D.Dense> places, ArrayView1D<uint, Stride1D.Dense> step, ArrayView1D<int, Stride1D.Dense> plan,
        int block, int tokens, int experts, int topK, float weightScale, ExpertScoring scoring = ExpertScoring.Softmax, ArrayView1D<float, Stride1D.Dense>? ofExpert = null, int groups = 0, int groupsUsed = 0)
    {
        if (!Supports(experts, topK)) throw new NotSupportedException($"ExpertRouter: {topK} of {experts} experts on {_accelerator.AcceleratorType}");
        if (!GroupsFit(experts, topK, groups, groupsUsed)) throw new ArgumentException($"{topK} of {experts} experts from the {groupsUsed} best of {groups} groups");
        if (ofExpert == null && _neutral == null) { var values = new float[NumbersOfExpert * MaxExperts]; for (int e = 0; e < MaxExperts; e++) values[NumbersOfExpert * e + 1] = values[NumbersOfExpert * e + 2] = 1f; _neutral = _accelerator.Allocate1D(values); }
        _route ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
            int, int, int, int, int, float, int, int, int>(RouteImpl);
        _route(new KernelConfig(tokens, _threads), logits, ofExpert ?? _neutral!.View, places, step, plan, _threads, block, tokens, experts, topK, weightScale, (int)scoring, groups, groupsUsed);
    }

    public void Dispose() { _neutral?.Dispose(); _neutral = null; }

    /// <summary>False when so many groups cannot be made of the experts, or the best of them have fewer experts than a token takes. One group or none is no choice by groups.</summary>
    internal static bool GroupsFit(int experts, int topK, int groups, int used) => groups <= 1 || experts % groups == 0 && experts / groups >= 2 && used >= 1 && used <= groups && used * (experts / groups) >= topK;

    /// <summary>What <see cref="Route"/> does with groups, on the host: the numbers of the experts outside the best groups become negative infinity. With a number that is none, nothing changes: the choice behind this says so.</summary>
    internal static void KeepBestGroups(Span<float> scores, int groups, int used)
    {
        int each = scores.Length / groups; var sums = new float[groups];
        for (int g = 0; g < groups; g++)
        {
            float first = float.NegativeInfinity, second = first;
            foreach (float s in scores.Slice(g * each, each)) { if (float.IsNaN(s)) return; if (s > first) { second = first; first = s; } else if (s > second) second = s; }
            sums[g] = first + second;
        }
        for (int g = 0; g < groups; g++)
        {
            int before = 0; for (int i = 0; i < groups; i++) if (sums[i] > sums[g] || sums[i] == sums[g] && i < g) before++;
            if (before >= used) scores.Slice(g * each, each).Fill(float.NegativeInfinity);
        }
    }

    /// <summary>1 / (1 + exp(-x)).</summary>
    internal static float SigmoidOf(float x) => x < -80f ? 0f : 1f / (1f + MathF.Exp(-x));

    // An expert's share of the softmax over all of them, or its sigmoid: what a bias for the choice is added to.
    private static float ProbabilityOf(ArrayView1D<float, Stride1D.Dense> logits, int row, int experts, int e, bool sigmoid)
    {
        float mine = logits[row + e], largest = mine, sum = 0f;
        if (!sigmoid)
        {
            for (int i = 0; i < experts; i++) { float other = logits[row + i]; if (other > largest) largest = other; }
            for (int i = 0; i < experts; i++) sum += MathF.Exp(logits[row + i] - largest);
            sum = MathF.Exp(mine - largest) / sum;
        }
        return sigmoid ? SigmoidOf(mine) : sum;
    }

    // Floats as ints of the same order: -0 like 0, and what is not a number above everything. In integers, because a shader compiler may assume that a float is a number.
    private static int Order(float value)
    {
        int bits = (int)Interop.FloatAsInt(value), size = bits & 0x7FFFFFFF;
        return size > 0x7F800000 ? int.MaxValue : bits < 0 ? -size : size;
    }

    // The number that has this order; not for one that is none.
    private static float Back(int order) => order < 0 ? -Interop.IntAsFloat((uint)-order) : Interop.IntAsFloat((uint)order);

    // One group for a token. An expert's rank = how many come before it; the first topK ranks are taken by exactly one expert each.
    private static void RouteImpl(ArrayView1D<float, Stride1D.Dense> logits, ArrayView1D<float, Stride1D.Dense> ofExpert, ArrayView1D<int, Stride1D.Dense> places, ArrayView1D<uint, Stride1D.Dense> step, ArrayView1D<int, Stride1D.Dense> plan,
        int threads, int block, int tokens, int experts, int topK, float weightScale, int scoring, int groups, int groupsUsed)
    {
        int token = Grid.IdxX, me = Group.IdxX, row = token * experts; bool byProbability = (scoring & (int)ExpertScoring.Biased) != 0 || groups > 1;
        var order = SharedMemory.Allocate<int>(MaxExperts);
        var groupOrder = SharedMemory.Allocate<int>(MaxExperts);
        var chosen = SharedMemory.Allocate<int>(MaxTopK);
        var weight = SharedMemory.Allocate<float>(MaxTopK);
        for (int e = me; e < experts; e += threads) 
        {
            int size = Order(logits[row + e]);
            if (byProbability && size != int.MaxValue) size = Order(ProbabilityOf(logits, row, experts, e, (scoring & (int)ExpertScoring.Sigmoid) != 0) + ((scoring & (int)ExpertScoring.Biased) != 0 ? ofExpert[NumbersOfExpert * e] : 0f));
            order[e] = size;
        }
        Group.Barrier();
        // The groups of experts: how good each is, then those outside the best ones fall behind every expert inside. The barriers stand outside of the conditions, as WebGPU wants them.
        int inGroup = groups > 1 ? experts / groups : experts;
        if (groups > 1)
            for (int g = me; g < groups; g += threads)
            {
                int best = int.MinValue, second = int.MinValue;
                for (int i = 0; i < inGroup; i++)
                {
                    int other = order[g * inGroup + i], less = Math.Min(best, other);
                    second = Math.Max(second, less); best = Math.Max(best, other);
                }
                groupOrder[g] = best == int.MaxValue ? best : Order(Back(best) + Back(second));
            }
        Group.Barrier();
        if (groups > 1)
            for (int e = me; e < experts; e += threads)
            {
                int g = e / inGroup, mine = groupOrder[g], before = 0;
                for (int i = 0; i < groups; i++)
                {
                    int other = groupOrder[i];
                    before += other > mine || (other == mine && i < g) ? 1 : 0;
                }
                if (before >= groupsUsed) order[e] = int.MinValue;
            }
        Group.Barrier();
        for (int e = me; e < experts; e += threads)
        {
            int mine = order[e], rank = 0;
            for (int i = 0; i < experts; i++)
            {
                int other = order[i];
                rank += other > mine || (other == mine && i < e) ? 1 : 0;
            }
            if (rank < topK) chosen[rank] = e;
        }
        Group.Barrier();
        if (me == 0)
        {
            bool number = order[chosen[0]] != int.MaxValue;
            bool ofAll = (scoring & (int)ExpertScoring.ShareOfAll) != 0, sigmoid = (scoring & (int)ExpertScoring.Sigmoid) != 0;
            // largest first, as the host sums them; with a bias the first is not always the one with the largest logit, and with groups a larger one may stand outside
            float largest = logits[row + chosen[0]], sum = 0f;
            if (byProbability)
            {
                for (int i = 1; i < topK; i++) { float other = logits[row + chosen[i]]; if (other > largest) largest = other; }
                if (ofAll) for (int e = 0; e < experts; e++) { float other = logits[row + e]; if (other > largest) largest = other; }
            }
            for (int i = 0; i < topK; i++) { float x = logits[row + chosen[i]], w = sigmoid ? SigmoidOf(x) : MathF.Exp(x - largest); weight[i] = w; sum += w; }
            if (ofAll) { sum = 0f; if (sigmoid) sum = 1f; else for (int e = 0; e < experts; e++) sum += MathF.Exp(logits[row + e] - largest); }
            if (sigmoid && (scoring & (int)ExpertScoring.AnySum) != 0) sum += NoSum; else if (sigmoid && sum < LeastSum) sum = LeastSum;
            float inverse = 1f / sum;
            for (int i = 0; i < topK; i++) weight[i] = weight[i] * inverse * ofExpert[NumbersOfExpert * chosen[i] + 1] * weightScale;
            // by expert, so that a token's sum does not depend on the order of its logits
            for (int i = 1; i < topK; i++)
                for (int j = i; j > 0; j--)
                {
                    int a = chosen[j - 1], b = chosen[j]; float wa = weight[j - 1], wb = weight[j];
                    bool swap = a > b;
                    chosen[j - 1] = swap ? b : a; chosen[j] = swap ? a : b;
                    weight[j - 1] = swap ? wb : wa; weight[j] = swap ? wa : wb;
                }

            int pairs = tokens * topK, first = token * topK, table = block * experts * PlacesOfExpert, at = 1 + 2 * topK * (block * tokens + token);
            int gateUp = FusedDequantMatMul.ExpertDownPlanInts * pairs;
            int missing = number ? 0 : 1;
            for (int i = 0; i < topK; i++)
            {
                int e = chosen[i], pair = first + i, place = table + e * PlacesOfExpert, gate = places[place], up = places[place + 1], down = places[place + 2];
                missing += gate < 0 ? 1 : 0;
                int bits = (int)Interop.FloatAsInt(weight[i]);
                plan[pair] = Math.Max(down, 0); plan[pairs + pair] = bits; plan[2 * pairs + pair] = pair;
                plan[gateUp + pair] = Math.Max(gate, 0); plan[gateUp + pairs + pair] = Math.Max(up, 0); plan[gateUp + 2 * pairs + pair] = token; plan[gateUp + 3 * pairs + pair] = (int)Interop.FloatAsInt(ofExpert[NumbersOfExpert * e + 2]);
                step[at + i] = number ? (uint)e : uint.MaxValue; step[at + topK + i] = (uint)bits;
            }
            if (missing > 0) Atomic.Min(ref step[0], (uint)block);
        }
    }
}
