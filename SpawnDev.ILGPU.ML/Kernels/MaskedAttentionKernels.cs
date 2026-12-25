using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The part of attention between the products query x key and probability x value, for scores [batch, heads, queries, keys] that are laid out: which keys a query may see, softmax over those, and 0 for a
/// query that may see none. No infinities are computed with: a key that is hidden is left out. <see cref="FusedAttentionKernel"/> does without the scores and is used where there is no mask.
/// </summary>
public class MaskedAttentionKernels(Accelerator accelerator) : IDisposable
{
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Visible>? _rows;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Visible>? _probabilities;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Visible, float>? _biased;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, float>? _cap;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _between;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>? _zero;

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Blocks>? _blocks;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Beams>? _trace;

    /// <summary>Which keys a query sees. Public because ILGPU's launchers, in an assembly of their own, take it.</summary>
    public struct Visible
    {
        /// <summary>Heads, queries of a head, keys.</summary>
        public int Heads, Queries, Keys;
        /// <summary>0: no mask; 1: not 0 = seen; 2: values that are added to the scores, minus infinity = hidden. Its strides over batch, heads and queries (0 where it has one entry for all) and
        /// the keys it speaks of; those behind them are hidden.</summary>
        public int Mask, MaskBatch, MaskHead, MaskQuery, MaskKeys;
        /// <summary>The key at the first query's own position.</summary>
        public int First;
        /// <summary>1: a batch entry has its own number of keys, and its queries are the last ones of them; 2: it has, but its first query is where <see cref="First"/> says. The number is what
        /// the counts hold and <see cref="CountMore"/>.</summary>
        public int Counted, CountMore;
        /// <summary>1: no key behind the query's own; how many before and behind it are seen (-1: all).</summary>
        public int Causal, Before, Behind;
        /// <summary>0: a hidden key counts nothing. Else what is added to the score of a key for each reason to hide it, so that a query that may see none still spreads over them, as ONNX Runtime has it.</summary>
        public float Filter;
        /// <summary>One more term in the sum of a softmax: 0: none, 1: exp(0), 2: exp(the head's sink).</summary>
        public int Sink;
    }

    /// <summary>A mask by blocks of tokens.</summary>
    public struct Blocks
    {
        /// <summary>Layouts there are (the heads take them in turn), blocks of a side of one, tokens of a block.</summary>
        public int Layouts, Side, Block;
        /// <summary>Heads, queries, keys, the place of the first query; 1: that is told by the number of an entry's last key.</summary>
        public int Heads, Queries, Keys, First, Counted;
    }

    /// <summary>Which beam a token of the cache came from.</summary>
    public struct Beams
    {
        /// <summary>Heads, tokens the cache has room for, values of a row, tokens that are read, beams of a text, and how many entries of the table a beam has.</summary>
        public int Heads, Room, Width, Keys, Count, Stride;
    }

    /// <summary>mask [batch, heads, queries, keys]: what the table [layouts, side, side] of blocks says about each query and key.</summary>
    internal void ByBlocks(ArrayView1D<float, Stride1D.Dense> table, ArrayView1D<float, Stride1D.Dense> last, ArrayView1D<float, Stride1D.Dense> mask, int count, Blocks s)
        => (_blocks ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Blocks>(BlocksImpl))(count, table, last, mask, s);

    private static void BlocksImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> table, ArrayView1D<float, Stride1D.Dense> last, ArrayView1D<float, Stride1D.Dense> mask, Blocks s)
    {
        int row = i / s.Keys, key = i - row * s.Keys, query = row % s.Queries, head = row / s.Queries, batch = head / s.Heads; head -= batch * s.Heads;
        int first = s.Counted != 0 ? (int)last[batch] + 1 - s.Queries : s.First, down = Math.Min((first + query) / s.Block, s.Side - 1), across = Math.Min(key / s.Block, s.Side - 1);
        mask[i] = table[(head % s.Layouts * s.Side + down) * s.Side + across];
    }

    /// <summary>output [batch, heads, keys, width]: the rows of the cache [batch, heads, room, width] a beam consists of; all but the last come from the beam that <paramref name="table"/> names.</summary>
    internal void Trace(ArrayView1D<float, Stride1D.Dense> cache, ArrayView1D<float, Stride1D.Dense> table, ArrayView1D<float, Stride1D.Dense> output, int count, Beams s)
        => (_trace ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Beams>(TraceImpl))(count, cache, table, output, s);

    private static void TraceImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> cache, ArrayView1D<float, Stride1D.Dense> table, ArrayView1D<float, Stride1D.Dense> output, Beams s)
    {
        int row = i / s.Width, at = i - row * s.Width, key = row % s.Keys, head = row / s.Keys, entry = head / s.Heads; head -= entry * s.Heads;
        int from = entry; if (key < s.Keys - 1) from = entry / s.Count * s.Count + (int)table[entry * s.Stride + key];
        output[i] = cache[((from * s.Heads + head) * s.Room + key) * s.Width + at];
    }

    /// <summary>scores = cap * tanh(scores / cap).</summary>
    internal void Cap(ArrayView1D<float, Stride1D.Dense> scores, int count, float cap)
        => (_cap ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, float>(CapImpl))(count, scores, cap);

    /// <summary>
    /// scores [batch, heads, queries, keys] -&gt; probabilities, in place. <paramref name="rows"/> holds two values a query. <paramref name="mask"/>, <paramref name="counts"/> (keys of a batch entry)
    /// and <paramref name="sinks"/> (a value a head) are any different buffers where <paramref name="s"/> says there is none.
    /// </summary>
    internal void Probabilities(ArrayView1D<float, Stride1D.Dense> scores, ArrayView1D<float, Stride1D.Dense> mask, ArrayView1D<float, Stride1D.Dense> counts, ArrayView1D<float, Stride1D.Dense> rows,
        ArrayView1D<float, Stride1D.Dense> sinks, int batch, Visible s)
    {
        int queries = checked(batch * s.Heads * s.Queries);
        if (queries == 0 || s.Keys == 0) return;
        _rows ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Visible>(RowsImpl);
        _probabilities ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Visible>(ProbabilitiesImpl);
        _rows(queries, scores, mask, counts, rows, sinks, s);
        _probabilities(checked(queries * s.Keys), scores, mask, counts, rows, s);
    }

    /// <summary>scores + mask, minus infinity for a hidden key: what a model asks for that wants to see them.</summary>
    internal void Biased(ArrayView1D<float, Stride1D.Dense> scores, ArrayView1D<float, Stride1D.Dense> mask, ArrayView1D<float, Stride1D.Dense> counts, int batch, Visible s, float hidden = float.NegativeInfinity)
        => (_biased ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, Visible, float>(BiasedImpl))
            (checked(batch * s.Heads * s.Queries * s.Keys), scores, mask, counts, s, hidden);

    /// <summary>mask [batch, keys]: 1 for the keys that lie before the end of their batch entry and, where the bounds hold the starts behind the ends, not before its start.</summary>
    internal void Between(ArrayView1D<float, Stride1D.Dense> bounds, ArrayView1D<float, Stride1D.Dense> mask, int batch, int keys, bool starts)
        => (_between ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(BetweenImpl))(batch * keys, bounds, mask, batch, keys, starts ? 1 : 0);

    private static void BetweenImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> bounds, ArrayView1D<float, Stride1D.Dense> mask, int batch, int keys, int starts)
    {
        int entry = i / keys, key = i - entry * keys; bool seen = key < (int)bounds[entry];
        if (starts != 0 && key < (int)bounds[batch + entry]) seen = false;
        mask[i] = seen ? 1f : 0f;
    }

    /// <summary>0 for the scores of the keys behind their query, and of those further than <paramref name="before"/> before it (-1: none).</summary>
    internal void ZeroHidden(ArrayView1D<float, Stride1D.Dense> scores, int count, int queries, int keys, int first, int before, bool causal)
        => (_zero ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(ZeroImpl))(count, scores, queries, keys, first, before, causal ? 1 : 0);

    private static void ZeroImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> scores, int queries, int keys, int first, int before, int causal)
    {
        int row = i / keys, key = i - row * keys, at = first + row % queries;
        float score = scores[i];
        if (causal != 0 && key > at || before >= 0 && key < at - before) score = 0f;
        scores[i] = score;
    }

    private static void CapImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> scores, float cap) => scores[i] = cap * MathF.Tanh(scores[i] / cap);

    /// <summary>The keys that a query sees as far as its position tells: from X on, before Y.</summary>
    private static Index2D Range(int query, int batch, ArrayView1D<float, Stride1D.Dense> counts, Visible s)
    {
        int first = s.First, from = 0, to = s.Keys;
        if (s.Counted != 0)
        {
            int count = (int)counts[batch] + s.CountMore;
            if (s.Counted == 1) first = count - s.Queries;
            to = Math.Min(to, count);
        }
        int at = first + query;
        if (s.Causal != 0) to = Math.Min(to, at + 1);
        if (s.Behind >= 0) to = Math.Min(to, at + s.Behind + 1);
        if (s.Before >= 0) from = Math.Max(from, at - s.Before);
        if (s.Mask != 0) to = Math.Min(to, s.MaskKeys);
        return new Index2D(from, to);
    }

    private static bool Nothing(float score) => Interop.FloatAsInt(score) == unchecked((int)0xFF800000);

    private static bool Hidden(float mask, int kind) => kind == 1 ? mask == 0f : kind == 2 && Interop.FloatAsInt(mask) == unchecked((int)0xFF800000);

    private static void RowsImpl(Index1D row, ArrayView1D<float, Stride1D.Dense> scores, ArrayView1D<float, Stride1D.Dense> mask, ArrayView1D<float, Stride1D.Dense> counts, ArrayView1D<float, Stride1D.Dense> rows,
        ArrayView1D<float, Stride1D.Dense> sinks, Visible s)
    {
        int query = row % s.Queries, head = row / s.Queries, batch = head / s.Heads; head -= batch * s.Heads;
        int maskAt = batch * s.MaskBatch + head * s.MaskHead + query * s.MaskQuery, at = row * s.Keys;
        var seen = Range(query, batch, counts, s);
        int from = s.Filter == 0f ? seen.X : 0, to = s.Filter == 0f ? seen.Y : s.Keys;
        float max = s.Sink == 2 ? sinks[head] : 0f; bool any = s.Sink != 0;
        for (int pass = 0; pass < 2; pass++)
        {
            // first the largest score, then the sum of exp(score - largest)
            float sum = pass == 1 && s.Sink != 0 ? MathF.Exp((s.Sink == 2 ? sinks[head] : 0f) - max) : 0f;
            for (int k = from; k < to; k++)
            {
                float score = scores[at + k], m = 0f;
                if (s.Mask != 0 && k < s.MaskKeys) m = mask[maskAt + k];
                bool hidden = Hidden(m, s.Mask), outside = k < seen.X || k >= seen.Y;
                if (Nothing(score) || s.Filter == 0f && hidden) continue;
                if (s.Mask == 2) score += m;
                if (hidden) score += s.Filter;
                if (outside) score += s.Filter;
                if (pass == 1) sum += MathF.Exp(score - max);
                else if (!any || score > max) { max = score; any = true; }
            }
            if (pass == 1) rows[2 * row + 1] = sum;
        }
        rows[2 * row] = max;
    }

    private static void ProbabilitiesImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> scores, ArrayView1D<float, Stride1D.Dense> mask, ArrayView1D<float, Stride1D.Dense> counts, ArrayView1D<float, Stride1D.Dense> rows, Visible s)
    {
        int row = i / s.Keys, key = i - row * s.Keys, query = row % s.Queries, head = row / s.Queries, batch = head / s.Heads; head -= batch * s.Heads;
        var seen = Range(query, batch, counts, s);
        float m = 0f, score = scores[i], result = 0f;
        if (s.Mask != 0 && key < s.MaskKeys) m = mask[batch * s.MaskBatch + head * s.MaskHead + query * s.MaskQuery + key];
        bool hidden = Hidden(m, s.Mask), outside = key < seen.X || key >= seen.Y;
        if (!Nothing(score) && (s.Filter != 0f || !hidden && !outside))
        {
            if (s.Mask == 2) score += m;
            if (hidden) score += s.Filter;
            if (outside) score += s.Filter;
            result = MathF.Exp(score - rows[2 * row]) / rows[2 * row + 1];
        }
        scores[i] = result;
    }

    private static void BiasedImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> scores, ArrayView1D<float, Stride1D.Dense> mask, ArrayView1D<float, Stride1D.Dense> counts, Visible s, float hidden)
    {
        int row = i / s.Keys, key = i - row * s.Keys, query = row % s.Queries, head = row / s.Queries, batch = head / s.Heads; head -= batch * s.Heads;
        var seen = Range(query, batch, counts, s);
        float result = hidden;
        if (key >= seen.X && key < seen.Y)
        {
            float m = 0f;
            if (s.Mask != 0) m = mask[batch * s.MaskBatch + head * s.MaskHead + query * s.MaskQuery + key];
            if (!Hidden(m, s.Mask)) result = s.Mask == 2 ? scores[i] + m : scores[i];
        }
        scores[i] = result;
    }

    /// <summary>Nothing to free: the kernels belong to the accelerator.</summary>
    public void Dispose() { }
}
