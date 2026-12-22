using ILGPU;
using ILGPU.Runtime;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace SpawnDev.ILGPU.ML.Kernels;

// Prompt attention where several query rows read the same keys (2026-12-22). The query heads of one K/V head need the same keys, and without a key list or a window so do neighbouring queries.
// The kernels that give every (query, head) its own lanes read them once each: Qwen4's sparse blocks (16 heads of 256 on 2 K/V heads, 2,051 keys a query) took 62 ms for 880 queries on an
// RTX 2060 (MEASURED by Lore), 59 GB of reads. Here a block holds the rows that share their keys, walks those keys once in tiles of 128, and scores every row against each.
//
// A tile: 1. A warp takes one key, its lanes read the key's dims together and dot them with all rows; a halving exchange (8 rows: 4 + 2 + 1 + 1 + 1 shuffles instead of 8 x 5) leaves each row's
// score on its own lanes. 2. Thread t turns the scores of key t into weights, against the row's running max. 3. Thread t adds its dims of V, weighted, for all rows. The earlier tiles' sums are
// rescaled when the max grows (online softmax). CUDA only.
public partial class FusedAttentionKernel
{
    /// <summary>
    /// Prompts read each key once for all rows that share it (CUDA). OFF by default, GGUF_ATTN_GROUP_ROWS=1 turns it on: it reads less but is slower. MEASURED by Lore 2026-12-22 (RTX 2060,
    /// Qwen4's attention, 16 heads of 256 on 2 K/V heads, ms on / off): 1,024 tokens 118 / 36, 2,048 tokens 358 / 70, 880 queries over key lists 426 / 61. The cause is not known yet.
    /// </summary>
    public static bool EnableGroupRows = Environment.GetEnvironmentVariable("GGUF_ATTN_GROUP_ROWS") == "1";
    /// <summary>Attentions of this instance that ran on the kernels for rows that share their keys (tests).</summary>
    public long GroupRowCalls { get; private set; }

    /// <summary>The fewest queries these kernels serve: below it is a decode step, for the split kernels (FusedAttentionKernel.SplitKeys.cs). Tests lower it.</summary>
    public static int GroupRowsMinQueries = 5;
    /// <summary>The fewest rows a block has to share its reads between. Tests lower it.</summary>
    public static int GroupRowsMinRows = 4;

    private const int SkChunk = 128;     // keys per tile
    private const int SkFloats = 2048;   // the most query values per block (rows x head dim) any shape has
    private const int SkMaxRows = 16;    // the most query rows any shape has

    /// <summary>Head width and the query rows (queries x heads per kv group) a block holds; rows x width is at most <see cref="SkFloats"/>.</summary>
    private interface ISplitShape
    {
        static abstract int Dim();
        static abstract int Rows();
        /// <summary>Dims of a key each of a warp's 32 lanes reads at once when scoring.</summary>
        static abstract int LaneDims();
        /// <summary>Dims a block handles at once, 32 lanes x <see cref="LaneDims"/>, and its threads: one a dim for V.</summary>
        static abstract int Pass();
        static abstract int Passes();
        /// <summary>Keys a warp scores: the chunk over the block's warps.</summary>
        static abstract int WarpKeys();
        /// <summary>The row whose score a lane holds after the rows were traded, whether it is the first of the lanes that hold it, and the sum over those.</summary>
        static abstract int RowOf(int lane);
        static abstract bool Leads(int lane);
        static abstract float SumRest(float x);
    }
    private struct Split64 : ISplitShape { public static int RowOf(int lane) => lane >> 1; public static bool Leads(int lane) => (lane & 1) == 0; public static float SumRest(float x) => x + Warp.ShuffleXor(x, 1); public static int Dim() => 64; public static int Rows() => 16; public static int LaneDims() => 2; public static int Pass() => 64; public static int Passes() => 1; public static int WarpKeys() => 64; }
    private struct Split128 : ISplitShape { public static int RowOf(int lane) => lane >> 1; public static bool Leads(int lane) => (lane & 1) == 0; public static float SumRest(float x) => x + Warp.ShuffleXor(x, 1); public static int Dim() => 128; public static int Rows() => 16; public static int LaneDims() => 4; public static int Pass() => 128; public static int Passes() => 1; public static int WarpKeys() => 32; }
    private struct Split256 : ISplitShape { public static int RowOf(int lane) => lane >> 2; public static bool Leads(int lane) => (lane & 3) == 0; public static float SumRest(float x) { x += Warp.ShuffleXor(x, 2); return x + Warp.ShuffleXor(x, 1); } public static int Dim() => 256; public static int Rows() => 8; public static int LaneDims() => 4; public static int Pass() => 128; public static int Passes() => 2; public static int WarpKeys() => 32; }

    private readonly Dictionary<(Type Value, Type Shape, Type Keys), object> _groupRowKernels = new();

    /// <summary>Whether the kernels for rows that share their keys take this attention. <paramref name="ownKeys"/>: each query has its own (a key list, a window), only its heads share them.</summary>
    private bool ServesGroupRows(int headDim, int seqQ, int rowsPerQuery, bool ownKeys)
    {
        if (!EnableGroupRows || _accelerator.AcceleratorType != AcceleratorType.Cuda || seqQ < GroupRowsMinQueries) return false;
        int maxRows = headDim switch { 64 => Split64.Rows(), 128 => Split128.Rows(), 256 => Split256.Rows(), _ => 0 };
        return rowsPerQuery <= maxRows && (ownKeys ? 1 : Math.Min(seqQ, maxRows / rowsPerQuery)) * rowsPerQuery >= GroupRowsMinRows;
    }

    private void DispatchGroupRows<T>(ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks, ArrayView1D<int, Stride1D.Dense> p, ArrayView1D<float, Stride1D.Dense>? list, bool windowed, int nHeads, int kvHeads, int seqQ, int headDim)
        where T : unmanaged, INumber<T>
    {
        if (headDim == 64) Shape<Split64>(); else if (headDim == 128) Shape<Split128>(); else Shape<Split256>();
        GroupRowCalls++;

        void Shape<TShape>() where TShape : struct, ISplitShape
        {
            if (list.HasValue) Keys<TShape, ListedKeys>(); else if (windowed) Keys<TShape, WindowKeys>(); else Keys<TShape, AllKeys>();
        }
        void Keys<TShape, TKeys>() where TShape : struct, ISplitShape where TKeys : struct, IKeyOrder
        {
            int setQueries = SetQueries<TShape, TKeys>(seqQ, nHeads / kvHeads);
            var config = new KernelConfig(kvHeads * ((seqQ + setQueries - 1) / setQueries), TShape.Pass());
            var key = (typeof(T), typeof(TShape), typeof(TKeys));
            if (list is { } l)
            {
                if (!_groupRowKernels.TryGetValue(key, out var k))
                    _groupRowKernels[key] = k = _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(GroupRowsListedImpl<T, TShape>);
                ((Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>)k)(config, Q, K, V, output, sinks, p, l);
                LastListedKernel = "rows";
                return;
            }
            if (!_groupRowKernels.TryGetValue(key, out var d))
                _groupRowKernels[key] = d = _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(GroupRowsImpl<T, TShape, TKeys>);
            ((Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>)d)(config, Q, K, V, output, sinks, p);
        }
    }

    /// <summary>The queries of a block: as many as its rows hold where they read the same keys, one where each has its own.</summary>
    private static int SetQueries<TShape, TKeys>(int seqQ, int rowsPerQuery) where TShape : struct, ISplitShape where TKeys : struct, IKeyOrder
        => IntrinsicMath.Min(TKeys.SharedBy(seqQ), TShape.Rows() / rowsPerQuery);

    private static void GroupRowsImpl<T, TShape, TKeys>(ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks, ArrayView1D<int, Stride1D.Dense> p) where T : unmanaged, INumber<T> where TShape : struct, ISplitShape where TKeys : struct, IKeyOrder
        => GroupRowsBody<T, TShape, TKeys>(Q, K, V, output, sinks, p, sinks);
    private static void GroupRowsListedImpl<T, TShape>(ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks, ArrayView1D<int, Stride1D.Dense> p, ArrayView1D<float, Stride1D.Dense> list) where T : unmanaged, INumber<T> where TShape : struct, ISplitShape
        => GroupRowsBody<T, TShape, ListedKeys>(Q, K, V, output, sinks, p, list);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Trade(float lower, float upper, int lane, int bit)
    {
        bool up = (lane & bit) != 0;
        return (up ? upper : lower) + Warp.ShuffleXor(up ? lower : upper, bit);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void GroupRowsBody<T, TShape, TKeys>(ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> sinks, ArrayView1D<int, Stride1D.Dense> p, ArrayView1D<float, Stride1D.Dense> list)
        where T : unmanaged, INumber<T> where TShape : struct, ISplitShape where TKeys : struct, IKeyOrder
    {
        int BH = p[0], SQ = p[1];
        float scale = Interop.IntAsFloat((uint)p[4]);
        int causal = p[5], window = p[6], kvOffset = p[7], gqaGroup = p[8], sinkCount = p[9], kvStride = p[10];
        int keyBudget = TKeys.Param(p, 15), keyShift = TKeys.Param(p, 16), lastSlot = TKeys.Param(p, 17);

        int kvHeads = BH / gqaGroup;
        int setQueries = SetQueries<TShape, TKeys>(SQ, gqaGroup);
        int kvHead = Grid.IdxX % kvHeads, firstQuery = Grid.IdxX / kvHeads * setQueries;
        int rows = IntrinsicMath.Min(setQueries, SQ - firstQuery) * gqaGroup;
        int tid = Group.IdxX, lane = tid % 32, warp = tid / 32;
        int kvBase = kvHead * (p[13] == 1 ? TShape.Dim() : kvStride);
        int kvTokenStride = p[13] == 1 ? kvHeads * TShape.Dim() : TShape.Dim();
        int firstPos = kvOffset + firstQuery, lastPos = firstPos + rows / gqaGroup - 1;
        int keyRow = firstQuery * keyBudget, blocks = TKeys.Blocks(keyBudget, keyShift, firstPos);
        int steps = TKeys.StepsTo(TKeys.Steps(p[2], kvOffset + SQ), causal, blocks, keyShift, lastPos);   // the same for the whole block: the barriers sit in its loop

        var sc = SharedMemory.Allocate<float>(SkMaxRows * SkChunk);     // [row][key]: a tile's scores, then its weights
        var wm = SharedMemory.Allocate<float>(4 * SkMaxRows);           // [warp][row]: each warp's largest score; at the end its sum of weights

        // this lane's dims of every query row
        var qr = new float[SkFloats / 32];
        for (int r = 0; r < TShape.Rows(); r++)
        {
            int own = r < rows ? r : 0;
            int sq = firstQuery + own / gqaGroup, bh = kvHead * gqaGroup + own % gqaGroup;
            int qBase = (p[12] == 1 ? sq * BH + bh : bh * SQ + sq) * TShape.Dim() + lane * TShape.LaneDims();
            for (int n = 0; n < TShape.Passes(); n++)
                for (int i = 0; i < TShape.LaneDims(); i++) qr[(r * TShape.Passes() + n) * TShape.LaneDims() + i] = Q[qBase + n * TShape.Pass() + i] * scale;
        }
        var acc = new float[SkMaxRows];     // [row][pass]: the weighted V of this thread's dims
        var top = new float[SkMaxRows];     // the rows' running max: every thread keeps the same
        var sum = new float[SkMaxRows];     // the weights of this thread's keys
        for (int r = 0; r < SkMaxRows; r++) { acc[r] = 0f; top[r] = -1e30f; sum[r] = 0f; }

        for (int tile = 0; tile < steps; tile += SkChunk)
        {
            // 1. scores
            int ownRow = TShape.RowOf(lane);
            float laneMax = -1e30f;
            for (int jj = 0; jj < TShape.WarpKeys(); jj++)
            {
                int j = warp * TShape.WarpKeys() + jj, step = tile + j;
                int key = TKeys.Key(list, keyRow, keyShift, blocks, firstPos, step);
                var red = new float[SkMaxRows];
                for (int r = 0; r < TShape.Rows(); r++) red[r] = 0f;
                if (step < steps)
                {
                    int kBase = kvBase + TKeys.Slot(key, lastSlot) * kvTokenStride + lane * TShape.LaneDims();
                    for (int n = 0; n < TShape.Passes(); n++)
                    {
                        var kd = new float[4];
                        for (int i = 0; i < TShape.LaneDims(); i++) kd[i] = PrecisionConvert.ConvertToSingle(K[kBase + n * TShape.Pass() + i]);
                        for (int r = 0; r < TShape.Rows(); r++)
                            for (int i = 0; i < TShape.LaneDims(); i++) red[r] = float.MultiplyAddEstimate(qr[(r * TShape.Passes() + n) * TShape.LaneDims() + i], kd[i], red[r]);
                    }
                }
                // add the lanes up: a lane keeps half of the rows it holds and trades the other half for its partner's part of its own, until it has one
                for (int r = 0; r < TShape.Rows() / 2; r++) red[r] = Trade(red[r], red[r + TShape.Rows() / 2], lane, 16);
                for (int r = 0; r < TShape.Rows() / 4; r++) red[r] = Trade(red[r], red[r + TShape.Rows() / 4], lane, 8);
                for (int r = 0; r < TShape.Rows() / 8; r++) red[r] = Trade(red[r], red[r + TShape.Rows() / 8], lane, 4);
                for (int r = 0; r < TShape.Rows() / 16; r++) red[r] = Trade(red[r], red[r + TShape.Rows() / 16], lane, 2);
                red[0] = TShape.SumRest(red[0]);
                int qPos = firstPos + ownRow / gqaGroup;
                bool valid = step < steps && (causal == 0 || key <= qPos) && key > qPos - window;
                float s = valid ? red[0] : -1e30f;
                laneMax = MathF.Max(laneMax, s);
                if (TShape.Leads(lane)) sc[ownRow * SkChunk + j] = s;
            }
            if (TShape.Leads(lane)) wm[warp * SkMaxRows + ownRow] = laneMax;
            Group.Barrier();

            // 2. weights, against the max so far; what was summed before is rescaled to it
            for (int r = 0; r < TShape.Rows(); r++)
            {
                if (r < rows)
                {
                    float m = top[r];
                    for (int w = 0; w < TShape.Pass() / 32; w++) m = MathF.Max(m, wm[w * SkMaxRows + r]);
                    float shrink = IntrinsicMath.Fast.Exp(top[r] - m), own = sum[r] * shrink;
                    top[r] = m;
                    for (int j = tid; j < SkChunk; j += TShape.Pass())
                    {
                        float w = m > -1e29f ? IntrinsicMath.Fast.Exp(sc[r * SkChunk + j] - m) : 0f;
                        sc[r * SkChunk + j] = w;
                        own += w;
                    }
                    sum[r] = own;
                    for (int n = 0; n < TShape.Passes(); n++) acc[r * TShape.Passes() + n] *= shrink;
                }
            }
            Group.Barrier();

            // 3. V
            for (int j = 0; j < SkChunk; j++)
            {
                int step = tile + j;
                if (step < steps)
                {
                    int vBase = kvBase + TKeys.Slot(TKeys.Key(list, keyRow, keyShift, blocks, firstPos, step), lastSlot) * kvTokenStride + tid;
                    for (int n = 0; n < TShape.Passes(); n++)
                    {
                        float vv = PrecisionConvert.ConvertToSingle(V[vBase + n * TShape.Pass()]);
                        for (int r = 0; r < TShape.Rows(); r++)
                            if (r < rows) acc[r * TShape.Passes() + n] = float.MultiplyAddEstimate(sc[r * SkChunk + j], vv, acc[r * TShape.Passes() + n]);
                    }
                }
            }
            Group.Barrier();                // the next tile overwrites the weights
        }

        // the rows' weights: over a warp, then over the block
        for (int r = 0; r < TShape.Rows(); r++)
        {
            float x = sum[r];
            x += Warp.ShuffleXor(x, 16);
            x += Warp.ShuffleXor(x, 8);
            x += Warp.ShuffleXor(x, 4);
            x += Warp.ShuffleXor(x, 2);
            x += Warp.ShuffleXor(x, 1);
            if (lane == 0) wm[warp * SkMaxRows + r] = x;
        }
        Group.Barrier();
        for (int r = 0; r < TShape.Rows(); r++)
        {
            if (r < rows)
            {
                int sq = firstQuery + r / gqaGroup, bh = kvHead * gqaGroup + r % gqaGroup;
                float total = 0f, shrink = 1f;
                for (int w = 0; w < TShape.Pass() / 32; w++) total += wm[w * SkMaxRows + r];
                if (sinkCount > 0)      // a score without a value
                {
                    float sink = sinks[bh % sinkCount], m = MathF.Max(top[r], sink);
                    shrink = IntrinsicMath.Fast.Exp(top[r] - m);
                    total = total * shrink + IntrinsicMath.Fast.Exp(sink - m);
                }
                float inv = shrink / (total + 1e-10f);
                int oBase = (p[11] == 1 ? sq * BH + bh : bh * SQ + sq) * TShape.Dim() + tid;
                for (int n = 0; n < TShape.Passes(); n++) output[oBase + n * TShape.Pass()] = acc[r * TShape.Passes() + n] * inv;
            }
        }
    }
}
