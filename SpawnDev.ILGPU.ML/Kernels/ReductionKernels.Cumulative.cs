using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

public partial class ReductionKernels
{
    internal const int Sum = 0, Product = 1, LogSumExp = 2;

    /// <summary>With an axis no longer than this each element adds up its own way there: one launch instead of two.</summary>
    private const int ShortAxis = 64;

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _cumulative;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _blockTotals, _cumulativeShort;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _expBelow;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _logPlus;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, int>? _integerQuotient;
    private MemoryBuffer1D<float, Stride1D.Dense>? _totals;
    private ContentParamBuffers<int>? _cumulativeParams;

    /// <summary>
    /// Running totals along the middle one of three dimensions (<paramref name="exclusive"/>: without the element itself; <paramref name="reverse"/>: from the end). The axis is cut into blocks of
    /// about its square root: each block's total first, then each element takes the blocks before its own and the elements before it in its own. Every backend can do that, and no thread loops for long.
    /// </summary>
    internal void Cumulative(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int outer, int length, int inner, int operation, bool exclusive, bool reverse)
    {
        int block = length <= ShortAxis ? length : (int)Math.Ceiling(Math.Sqrt(length)), blocks = (length + block - 1) / block, count = outer * length * inner;
        var words = new[] { length, inner, block, blocks, operation, exclusive ? 1 : 0, reverse ? 1 : 0 };
        var p = Graph.GraphExecutor.UseCaptureParamSlots ? CaptureParamArena.Shared(_accelerator).RentStableSlot(words) : (_cumulativeParams ??= new(_accelerator)).Get(words);
        if (blocks == 1)
        {
            (_cumulativeShort ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(CumulativeShortImpl))(count, input, output, p);
            return;
        }
        int need = outer * blocks * inner;
        if (_totals == null || _totals.Length < need) { _totals?.Dispose(); _totals = _accelerator.Allocate1D<float>(need); }
        var totals = _totals.View.SubView(0, need);
        (_blockTotals ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(BlockTotalsImpl))(need, input, totals, p);
        (_cumulative ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(CumulativeImpl))
            (count, input, totals, output, p);
    }

    private static float Nothing(int op) => op == Sum ? 0f : op == Product ? 1f : float.NegativeInfinity;

    private static bool NoNumber(float x) => (Interop.FloatAsInt(x) & 0x7FFFFFFFu) > 0x7F800000u;

    private static float Step(float a, float b, int op)
    {
        if (op == Sum) return a + b;
        if (op == Product) return a * b;
        if (a == b) return a + 0.69314718f;      // two equal infinities too, whose difference is no number
        if (NoNumber(a)) return a;
        if (NoNumber(b)) return b;                // WebGL's exp and log make a number of it
        bool more = a > b; float most = more ? a : b, least = more ? b : a;
        return most + MathF.Log(1f + MathF.Exp(least - most));
    }

    // the elements from..to-1 along the axis, counted from the end that the totals begin at
    private static float Along(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<int, Stride1D.Dense> p, int o, int i, int from, int to, float value)
    {
        int length = p[0], inner = p[1], op = p[4], reverse = p[6];
        for (int s = from; s < to; s++) value = Step(value, input[(o * length + (reverse != 0 ? length - 1 - s : s)) * inner + i], op);
        return value;
    }

    private static void BlockTotalsImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> totals, ArrayView1D<int, Stride1D.Dense> p)
    {
        int inner = p[1], block = p[2], blocks = p[3], oa = idx / inner, o = oa / blocks, b = oa - o * blocks;
        totals[idx] = Along(input, p, o, idx - oa * inner, b * block, IntrinsicMath.Min((b + 1) * block, p[0]), Nothing(p[4]));
    }

    private static void CumulativeImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> totals, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int length = p[0], inner = p[1], block = p[2], blocks = p[3], op = p[4], oa = idx / inner, i = idx - oa * inner, o = oa / length, a = oa - o * length;
        int at = p[6] != 0 ? length - 1 - a : a, mine = at / block;
        float value = Nothing(op);
        for (int b = 0; b < mine; b++) value = Step(value, totals[(o * blocks + b) * inner + i], op);
        output[idx] = Along(input, p, o, i, mine * block, p[5] != 0 ? at : at + 1, value);
    }

    private static void CumulativeShortImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int length = p[0], inner = p[1], oa = idx / inner, o = oa / length, a = oa - o * length, at = p[6] != 0 ? length - 1 - a : a;
        output[idx] = Along(input, p, o, idx - oa * inner, 0, p[5] != 0 ? at : at + 1, Nothing(p[4]));
    }

    /// <summary>output = exp(input - most), with one <paramref name="most"/> for each result of a reduction of [outer, length, inner]: at most 1.</summary>
    internal void ExpBelow(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> most, ArrayView1D<float, Stride1D.Dense> output, int length, int inner, int count)
        => (_expBelow ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(ExpBelowImpl))(count, input, most, output, length, inner);

    private static void ExpBelowImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> most, ArrayView1D<float, Stride1D.Dense> output, int length, int inner)
    {
        int oa = idx / inner;
        float x = input[idx], m = most[oa / length * inner + (idx - oa * inner)];
        output[idx] = x == m ? 1f : MathF.Exp(x - m);      // equal infinities have no difference
    }

    /// <summary>values = log(values) + plus.</summary>
    internal void LogPlus(ArrayView1D<float, Stride1D.Dense> values, ArrayView1D<float, Stride1D.Dense> plus, int count)
        => (_logPlus ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(LogPlusImpl))(count, values, plus);

    private static void LogPlusImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> values, ArrayView1D<float, Stride1D.Dense> plus) => values[i] = MathF.Log(values[i]) + plus[i];

    /// <summary>values = values / divisor, cut off toward zero and computed in integers.</summary>
    internal void IntegerQuotient(ArrayView1D<float, Stride1D.Dense> values, int divisor, int count)
        => (_integerQuotient ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, int>(IntegerQuotientImpl))(count, values, divisor);

    private static void IntegerQuotientImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> values, int divisor) => values[i] = (int)values[i] / divisor;

    private void DisposeCumulative()
    {
        _totals?.Dispose(); _totals = null;
        _cumulativeParams?.Dispose(); _cumulativeParams = null;
    }
}
