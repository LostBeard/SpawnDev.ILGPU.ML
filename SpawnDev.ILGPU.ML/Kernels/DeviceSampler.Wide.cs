using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;
using IV = ArrayView1D<int, Stride1D.Dense>;

// A nucleus (or a top-k) of more tokens than TopKKernels.K. An answer in plain language has many: a short story by Qwen3.5 0.8B at temperature 0.8 and top-p 0.95 left 42 of 256 draws to the host, each of which read 248,320 logits back, and wrote 137 tokens a second in
// Chrome where the card can write 350 (RTX 4070, 2027-01-02). Five launches behind the draw, which return at once when it has answered:
//   1. the tokens within 20 T of the best counted by their distance to it, in Steps steps;
//   2. the step by which the nucleus surely ends: what lies behind it, each token counted as the heaviest its step can have, is no more than the nucleus leaves over;
//   3. the tokens down to there gathered, WideCap at most (more, a row that is nearly flat, is still the host's);
//   4. each one's rank and the mass down to it: a thread a token, which looks at all the others;
//   5. the draw: two searches in those sums, in the host's order (best first, equal ones by their number).
public sealed partial class DeviceSampler
{
    private const int Steps = 1024;
    /// <summary>Most tokens the device draws from.</summary>
    public const int WideCap = TopKKernels.SelectCap;
    /// <summary>Tests: false leaves every draw past <see cref="TopKKernels.K"/> candidates to the host.</summary>
    internal static bool Wide = true;

    // _out: [0] the token or -1, [1] the last step that is gathered, [2] tokens gathered, [3] the window's mass as its bits
    private MemoryBuffer1D<int, Stride1D.Dense>? _steps, _byRank; private MemoryBuffer1D<float, Stride1D.Dense>? _massTo;
    private Action<Index1D, FV, FV, FV, IV, IV>? _count; private Action<Index1D, IV, FV, IV, int>? _end; private Action<Index1D, FV, FV, FV, IV, FV, IV>? _gather;
    private Action<Index1D, FV, IV, FV, FV, IV, FV, IV, IV>? _rank; private Action<Index1D, FV, IV, FV, IV, int>? _drawWide;

    private void DrawWide(FV row, Strategy strategy)
    {
        if (!Wide || strategy == Strategy.Greedy) return;
        if (_steps == null)
        {
            _steps = _acc.Allocate1D<int>(Steps); _steps.MemSetToZero(); _byRank = _acc.Allocate1D<int>(WideCap); _massTo = _acc.Allocate1D<float>(WideCap);
            _count = _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, IV, IV>(CountImpl); _end = _acc.LoadAutoGroupedStreamKernel<Index1D, IV, FV, IV, int>(EndImpl); _gather = _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, IV, FV, IV>(GatherImpl);
            _rank = _acc.LoadAutoGroupedStreamKernel<Index1D, FV, IV, FV, FV, IV, FV, IV, IV>(RankImpl); _drawWide = _acc.LoadAutoGroupedStreamKernel<Index1D, FV, IV, FV, IV, int>(DrawWideImpl);
        }
        _count!(_vocab, row, _cand!.View, _params.View, _out.View, _steps.View);
        _end!(Steps, _steps.View, _params.View, _out.View, (int)strategy);
        _gather!(_vocab, row, _cand.View, _params.View, _out.View, _selV!.View, _selI!.View);
        _rank!(WideCap, _selV.View, _selI.View, _cand.View, _params.View, _out.View, _massTo!.View, _byRank!.View, _steps.View);
        _drawWide!(1, _massTo.View, _byRank.View, _params.View, _out.View, (int)strategy);
    }

    // how far a token is from the best, in steps; Steps and more: outside of the window
    private static int StepOf(float v, float max, float T)
    {
        float far = (max - v) / T; if (!(far <= 20f)) return Steps;      // also -Infinity
        return Math.Min((int)(far * (Steps / 20f)), Steps - 1);
    }

    private static void CountImpl(Index1D i, FV logits, FV cand, FV prm, IV drawn, IV steps)
    {
        if (drawn[0] >= 0) return;
        int step = StepOf(logits[i], cand[0], prm[0]); if (step < Steps) Atomic.Add(ref steps[step], 1);
    }

    private static void EndImpl(Index1D i, IV steps, FV prm, IV drawn, int strategy)
    {
        if (drawn[0] >= 0) return;
        int step = i, n = 0; float behind = 0f;
        for (int s = 0; s < Steps; s++) { int at = steps[s]; if (s <= step) n += at; else if (at > 0) behind += at * MathF.Exp(-s * (20f / Steps)); }
        bool holds = strategy == (int)Strategy.TopK ? n >= (int)prm[3] : behind <= (1f - prm[1]) * Interop.IntAsFloat((uint)drawn[3]);
        if (holds) Atomic.Min(ref drawn[1], Math.Min(step + 1, Steps - 1));      // one more than it takes: the sums are rounded
    }

    private static void GatherImpl(Index1D i, FV logits, FV cand, FV prm, IV drawn, FV values, IV ids)
    {
        if (drawn[0] >= 0) return;
        float v = logits[i]; int step = StepOf(v, cand[0], prm[0]); if (step > drawn[1]) return;
        int slot = Atomic.Add(ref drawn[2], 1); if (slot < WideCap) { values[slot] = v; ids[slot] = i; }
    }

    private static void RankImpl(Index1D i, FV values, IV ids, FV cand, FV prm, IV drawn, FV massTo, IV byRank, IV steps)
    {
        if (drawn[0] >= 0) return;
        int own = i, n = drawn[2]; if (own < Steps) steps[own] = 0;      // for the next draw
        if (n > WideCap || own >= n) return;
        float v = values[own], max = cand[0], T = prm[0], mass = MathF.Exp((v - max) / T); int id = ids[own], rank = 0;
        for (int o = 0; o < n; o++)
        {
            float w = values[o]; bool before = w > v; if (w == v) before = ids[o] < id;
            if (before) { rank++; mass += MathF.Exp((w - max) / T); }
        }
        massTo[rank] = mass; byRank[rank] = id;
    }

    private static void DrawWideImpl(Index1D i, FV massTo, IV byRank, FV prm, IV drawn, int strategy)
    {
        int n = drawn[2]; if (drawn[0] >= 0 || n > WideCap || n < 1) return;
        int last = strategy == (int)Strategy.TopK ? Math.Min((int)prm[3], n) - 1 : FirstAt(massTo, n - 1, prm[1] * Interop.IntAsFloat((uint)drawn[3]));
        drawn[0] = byRank[FirstAt(massTo, last, prm[2] * massTo[last])];
    }
    // the first rank up to `last` whose mass reaches `mass`; `last` if none does
    private static int FirstAt(FV massTo, int last, float mass)
    {
        int lo = 0, hi = last;
        for (int s = 0; s < 13 && lo < hi; s++) { int mid = (lo + hi) >> 1; if (massTo[mid] >= mass) hi = mid; else lo = mid + 1; }
        return lo;
    }

    private void DisposeWide() { _steps?.Dispose(); _byRank?.Dispose(); _massTo?.Dispose(); }
}
