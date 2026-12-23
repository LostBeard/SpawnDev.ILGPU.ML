using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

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
public sealed class ExpertRouter
{
    /// <summary>The most experts of a block and the most of them a token uses.</summary>
    public const int MaxExperts = 512, MaxTopK = 16;
    /// <summary>Ints of an expert in the table of places: where its gate, up and down matrices begin.</summary>
    public const int PlacesOfExpert = 3;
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
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
        int, int, int, int, int, float>? _route;

    public ExpertRouter(Accelerator accelerator)
    {
        _accelerator = accelerator;
        _threads = Math.Min(256, (int)accelerator.MaxGroupSize.X);
    }

    /// <summary>Not on WebGL (no shared memory) and not on Wasm, where the expert products have no plan either.</summary>
    public bool Supports(int experts, int topK) => _accelerator.AcceleratorType is not (AcceleratorType.WebGL or AcceleratorType.Wasm) && experts <= MaxExperts && topK <= MaxTopK && topK <= experts;

    /// <summary>
    /// <paramref name="logits"/> [tokens, experts] -> each token's <paramref name="topK"/> largest (equal ones: the lower index), the softmax over them times <paramref name="weightScale"/>, and the
    /// plan for tokens x topK pairs: first ExpertsDown's, behind it ExpertsGateUp's. A pair's row in act is token * topK + its place among the token's experts, in rising order.
    /// The plan of a block with a missing expert points at place 0 for it, inside the pool. A logit that is not a number stops the step too: its token's experts are written as -1.
    /// </summary>
    public void Route(ArrayView1D<float, Stride1D.Dense> logits, ArrayView1D<int, Stride1D.Dense> places, ArrayView1D<uint, Stride1D.Dense> step, ArrayView1D<int, Stride1D.Dense> plan,
        int block, int tokens, int experts, int topK, float weightScale)
    {
        if (!Supports(experts, topK)) throw new NotSupportedException($"ExpertRouter: {topK} of {experts} experts on {_accelerator.AcceleratorType}");
        _route ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
            int, int, int, int, int, float>(RouteImpl);
        _route(new KernelConfig(tokens, _threads), logits, places, step, plan, _threads, block, tokens, experts, topK, weightScale);
    }

    // Floats as ints of the same order: -0 like 0, and what is not a number above everything. In integers, because a shader compiler may assume that a float is a number.
    private static int Order(float value)
    {
        int bits = (int)Interop.FloatAsInt(value), size = bits & 0x7FFFFFFF;
        return size > 0x7F800000 ? int.MaxValue : bits < 0 ? -size : size;
    }

    // One group for a token. An expert's rank = how many come before it; the first topK ranks are taken by exactly one expert each.
    private static void RouteImpl(ArrayView1D<float, Stride1D.Dense> logits, ArrayView1D<int, Stride1D.Dense> places, ArrayView1D<uint, Stride1D.Dense> step, ArrayView1D<int, Stride1D.Dense> plan,
        int threads, int block, int tokens, int experts, int topK, float weightScale)
    {
        int token = Grid.IdxX, me = Group.IdxX, row = token * experts;
        var order = SharedMemory.Allocate<int>(MaxExperts);
        var chosen = SharedMemory.Allocate<int>(MaxTopK);
        var weight = SharedMemory.Allocate<float>(MaxTopK);
        for (int e = me; e < experts; e += threads) order[e] = Order(logits[row + e]);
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
            // largest first, as the host sums them
            float largest = logits[row + chosen[0]], sum = 0f;
            for (int i = 0; i < topK; i++) { float w = MathF.Exp(logits[row + chosen[i]] - largest); weight[i] = w; sum += w; }
            float inverse = 1f / sum;
            for (int i = 0; i < topK; i++) weight[i] = weight[i] * inverse * weightScale;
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
                plan[gateUp + pair] = Math.Max(gate, 0); plan[gateUp + pairs + pair] = Math.Max(up, 0); plan[gateUp + 2 * pairs + pair] = token;
                step[at + i] = number ? (uint)e : uint.MaxValue; step[at + topK + i] = (uint)bits;
            }
            if (missing > 0) Atomic.Min(ref step[0], (uint)block);
        }
    }
}
