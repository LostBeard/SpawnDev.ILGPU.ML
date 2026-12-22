using ILGPU;
using ILGPU.Runtime;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace SpawnDev.ILGPU.ML.Kernels;

// Split-KV decode attention (flash-decoding). A decode step has ONE query per head. The grouped kernel gives each head a single 64-thread block that walks the whole context, so a
// 3,165-token context used 32 blocks and took 0.53 ms per layer where the bandwidth floor is ~0.03 ms (MEASURED 2026-10-16, RTX 4070, bfloat16 KV). Here the keys are cut into chunks of
// SkChunk: one block per (kv head, chunk) scores its 128 keys (every query row of the kv group at once), softmaxes them, accumulates V and writes (max, sum, accumulator); a second small
// kernel merges the chunks of each query with the usual log-sum-exp rescale. CUDA, heads of 64, 128 or 256, a few queries over at least SplitKvMinKeys keys.
//
// Heads of 256 and key lists (2026-12-22, Qwen4: 16 query heads of 256 on 2 K/V heads): the register kernel gives a decode step 8 warps that walk 2,051 keys one after another, 1.73 ms a
// block (MEASURED by Lore, RTX 2060, fp32 KV) where reading the 8.4 MB takes 0.025. A block holds half as many query rows of twice the width: the same shared memory and registers.
//
// Heads of 64 and sinks (2026-12-22, gpt-oss: 64 query heads of 64 on 8 K/V heads): 1.60 ms a block after 2,500 tokens on the register kernel (MEASURED by Lore, RTX 2060, bf16 KV), 0.17
// after 100. A block of 64 threads: a lane reads two of a key's 64 dims. The sink is one more score of the query, without a value: it joins where the chunks are merged.
public partial class FusedAttentionKernel
{
    /// <summary>Decode steps spread their keys over many blocks (CUDA). GGUF_ATTN_SPLITKV=0 turns it off (the A/B).</summary>
    public static bool EnableSplitKvDecode = Environment.GetEnvironmentVariable("GGUF_ATTN_SPLITKV") != "0";
    /// <summary>The fewest keys the split serves: below it one block per query is as good. Tests lower it to reach the split with small fixtures.</summary>
    public static int SplitKvMinKeys = 512;
    /// <summary>Attentions of this instance that ran on the split-KV kernels (tests).</summary>
    public long SplitKvCalls { get; private set; }

    private const int SkChunk = 128;     // keys per block
    private const int SkFloats = 2048;   // the most query values per block (rows x head dim) any shape has
    private const int SkMaxRows = 16;    // the most query rows any shape has
    private const int SkListQueries = 4; // over a key list each query has its own blocks, so this many share nothing but the launch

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
        /// <summary>The row whose score a lane holds after the rows were traded (FusedAttentionKernel.GroupRows.cs), whether it is the first of the lanes that hold it, and the sum over those.</summary>
        static abstract int RowOf(int lane);
        static abstract bool Leads(int lane);
        static abstract float SumRest(float x);
    }
    private struct Split64 : ISplitShape { public static int RowOf(int lane) => lane >> 1; public static bool Leads(int lane) => (lane & 1) == 0; public static float SumRest(float x) => x + Warp.ShuffleXor(x, 1); public static int Dim() => 64; public static int Rows() => 16; public static int LaneDims() => 2; public static int Pass() => 64; public static int Passes() => 1; public static int WarpKeys() => 64; }
    private struct Split128 : ISplitShape { public static int RowOf(int lane) => lane >> 1; public static bool Leads(int lane) => (lane & 1) == 0; public static float SumRest(float x) => x + Warp.ShuffleXor(x, 1); public static int Dim() => 128; public static int Rows() => 16; public static int LaneDims() => 4; public static int Pass() => 128; public static int Passes() => 1; public static int WarpKeys() => 32; }
    private struct Split256 : ISplitShape { public static int RowOf(int lane) => lane >> 2; public static bool Leads(int lane) => (lane & 3) == 0; public static float SumRest(float x) { x += Warp.ShuffleXor(x, 2); return x + Warp.ShuffleXor(x, 1); } public static int Dim() => 256; public static int Rows() => 8; public static int LaneDims() => 4; public static int Pass() => 128; public static int Passes() => 2; public static int WarpKeys() => 32; }

    private readonly Dictionary<(Type Value, Type Shape, Type Keys), object> _splitKernels = new();
    private readonly Dictionary<(Type Shape, Type Keys), Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>> _splitCombine = new();
    private MemoryBuffer1D<float, Stride1D.Dense>? _splitScratch;
    private readonly List<MemoryBuffer1D<float, Stride1D.Dense>> _retiredSplitScratch = new();

    /// <summary>The partial results of the split-KV kernel: kept between calls and grown when needed (a replaced buffer is kept until Dispose: a launch may still reference it).</summary>
    private ArrayView1D<float, Stride1D.Dense> SplitScratch(int floats)
    {
        if (_splitScratch == null || _splitScratch.Length < floats)
        {
            if (_splitScratch != null) _retiredSplitScratch.Add(_splitScratch);
            _splitScratch = _accelerator.Allocate1D<float>(Math.Max(floats, 1 << 16));
        }
        return _splitScratch.View;
    }

    private static int SplitChunks(int keys) => (keys + SkChunk - 1) / SkChunk;

    /// <summary>Whether the split-KV kernels take this attention. <paramref name="keys"/>: the keys a query walks. <paramref name="ownKeys"/>: each query has its own (a key list, a window).</summary>
    private bool ServesSplitKv(int headDim, int seqQ, int rowsPerQuery, int keys, bool ownKeys)
    {
        if (!EnableSplitKvDecode || _accelerator.AcceleratorType != AcceleratorType.Cuda || keys < SplitKvMinKeys) return false;
        int maxRows = headDim switch { 64 => Split64.Rows(), 128 => Split128.Rows(), 256 => Split256.Rows(), _ => 0 };
        return ownKeys ? seqQ <= SkListQueries && rowsPerQuery <= maxRows : (long)seqQ * rowsPerQuery <= maxRows;
    }

    private void DispatchSplitKv<T>(ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks, ArrayView1D<int, Stride1D.Dense> p, ArrayView1D<float, Stride1D.Dense>? list, bool windowed, int nHeads, int kvHeads, int seqQ, int headDim, int chunks)
        where T : unmanaged, INumber<T>
    {
        if (headDim == 64) Shape<Split64>(); else if (headDim == 128) Shape<Split128>(); else Shape<Split256>();
        SplitKvCalls++;

        void Shape<TShape>() where TShape : struct, ISplitShape
        {
            if (list.HasValue) Keys<TShape, ListedKeys>(); else if (windowed) Keys<TShape, WindowKeys>(); else Keys<TShape, AllKeys>();
        }
        void Keys<TShape, TKeys>() where TShape : struct, ISplitShape where TKeys : struct, IKeyOrder
        {
            int shared = TKeys.SharedBy(seqQ);                                          // a block's rows read the same keys: where each query has its own, they are the heads of one
            int blocks = kvHeads * chunks * (seqQ / shared), rows = nHeads / kvHeads * shared;
            var scratch = SplitScratch(checked(blocks * rows * (headDim + 2)));
            var config = new KernelConfig(blocks, TShape.Pass());
            var key = (typeof(T), typeof(TShape), typeof(TKeys));
            if (list is { } l)
            {
                if (!_splitKernels.TryGetValue(key, out var k))
                    _splitKernels[key] = k = _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
                        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(SplitKvPartialListedImpl<T, TShape>);
                ((Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>)k)(config, Q, K, V, scratch, p, l);
                LastListedKernel = "split";
            }
            else
            {
                if (!_splitKernels.TryGetValue(key, out var k))
                    _splitKernels[key] = k = _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
                        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(SplitKvPartialImpl<T, TShape, TKeys>);
                ((Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>>)k)(config, Q, K, V, scratch, p);
            }
            if (!_splitCombine.TryGetValue((typeof(TShape), typeof(TKeys)), out var combine))
                _splitCombine[(typeof(TShape), typeof(TKeys))] = combine = _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>>(SplitKvCombineImpl<TShape, TKeys>);
            combine(new KernelConfig(nHeads * seqQ, TShape.Pass()), scratch, output, p, sinks);
        }
    }

    private void DisposeSplitKv()
    {
        _splitScratch?.Dispose(); _splitScratch = null;
        foreach (var b in _retiredSplitScratch) b.Dispose();
        _retiredSplitScratch.Clear();
    }

    private static void SplitKvPartialImpl<T, TShape, TKeys>(ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, ArrayView1D<float, Stride1D.Dense> partials,
        ArrayView1D<int, Stride1D.Dense> p) where T : unmanaged, INumber<T> where TShape : struct, ISplitShape where TKeys : struct, IKeyOrder
        => SplitKvPartialBody<T, TShape, TKeys>(Q, K, V, partials, p, Q);
    private static void SplitKvPartialListedImpl<T, TShape>(ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, ArrayView1D<float, Stride1D.Dense> partials,
        ArrayView1D<int, Stride1D.Dense> p, ArrayView1D<float, Stride1D.Dense> list) where T : unmanaged, INumber<T> where TShape : struct, ISplitShape
        => SplitKvPartialBody<T, TShape, ListedKeys>(Q, K, V, partials, p, list);

    /// <summary>
    /// Pass 1. Block = (query set, kv head, chunk of 128 keys); its rows are the (query, head of this kv group) pairs that read the same keys. Writes per row the chunk's max score, the sum
    /// of exp(score - max) and the accumulator sum exp(score - max) * V to <c>partials[((set * nSplits + chunk) * rows + row) * (dim + 2)]</c>, set = query set * kvHeads + kvHead.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SplitKvPartialBody<T, TShape, TKeys>(ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V,
        ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<int, Stride1D.Dense> p, ArrayView1D<float, Stride1D.Dense> list)
        where T : unmanaged, INumber<T> where TShape : struct, ISplitShape where TKeys : struct, IKeyOrder
    {
        int BH = p[0], SQ = p[1], steps = TKeys.Steps(p[2], p[7] + p[1]);
        float scale = Interop.IntAsFloat((uint)p[4]);
        int causal = p[5];
        int window = p[6];
        int kvOffset = p[7];
        int gqaGroup = p[8];
        int kvStride = p[10];
        int nSplits = p[14];
        int keyBudget = TKeys.Param(p, 15), keyShift = TKeys.Param(p, 16), lastSlot = TKeys.Param(p, 17);

        int kvHeads = BH / gqaGroup;
        int setQueries = TKeys.SharedBy(SQ);
        int rows = setQueries * gqaGroup;
        int set = Grid.IdxX / nSplits;
        int split = Grid.IdxX % nSplits;
        int kvHead = set % kvHeads;
        int firstQuery = set / kvHeads * setQueries;
        int tid = Group.IdxX;
        int kvHeadStride = p[13] == 1 ? TShape.Dim() : kvStride;
        int kvTokenStride = p[13] == 1 ? kvHeads * TShape.Dim() : TShape.Dim();
        int firstPos = kvOffset + firstQuery;                                       // a set over a key list is one query: this is its position
        int keyRow = firstQuery * keyBudget, blocks = TKeys.Blocks(keyBudget, keyShift, firstPos);

        var qs = SharedMemory.Allocate<float>(SkFloats);
        var sc = SharedMemory.Allocate<float>(SkMaxRows * SkChunk);
        var rowM = SharedMemory.Allocate<float>(SkMaxRows);
        var rowL = SharedMemory.Allocate<float>(SkMaxRows);

        for (int i = tid; i < rows * TShape.Dim(); i += TShape.Pass())
        {
            int r = i / TShape.Dim(), d = i % TShape.Dim();
            int sq = firstQuery + r / gqaGroup;
            int bh = kvHead * gqaGroup + r % gqaGroup;
            int qBase = p[12] == 1 ? (sq * BH + bh) * TShape.Dim() : (bh * SQ + sq) * TShape.Dim();
            qs[i] = Q[qBase + d] * scale;
        }
        Group.Barrier();

        // Scores. A warp takes one key at a time and its 32 lanes read 128 of the key's dims together (4 each: one coalesced row; a head of 64: 2 each), dot them with the query rows they hold
        // in registers, and add the lanes up with butterfly shuffles; lane r then keeps row r's score. 4 warps x 32 keys (2 x 64) = the chunk's 128 keys. (shfl.sync: every thread of the warp takes part, so what
        // surrounds the shuffles may depend on the block and the warp, never on the lane.)
        int lane = tid % 32, warp = tid / 32;
        var qr = new float[SkFloats / 32];
        for (int r = 0; r < TShape.Rows(); r++)
            for (int n = 0; n < TShape.Passes(); n++)
                for (int i = 0; i < TShape.LaneDims(); i++) qr[(r * TShape.Passes() + n) * TShape.LaneDims() + i] = qs[r * TShape.Dim() + n * TShape.Pass() + lane * TShape.LaneDims() + i];
        for (int jj = 0; jj < TShape.WarpKeys(); jj++)
        {
            int j = warp * TShape.WarpKeys() + jj;
            int step = split * SkChunk + j;
            int key = TKeys.Key(list, keyRow, keyShift, blocks, firstPos, step);
            var red = new float[SkMaxRows];
            for (int r = 0; r < TShape.Rows(); r++) red[r] = 0f;
            if (step < steps)
            {
                int kBase = kvHead * kvHeadStride + TKeys.Slot(key, lastSlot) * kvTokenStride + lane * TShape.LaneDims();
                for (int n = 0; n < TShape.Passes(); n++)
                {
                    var kd = new float[4];
                    for (int i = 0; i < TShape.LaneDims(); i++) kd[i] = PrecisionConvert.ConvertToSingle(K[kBase + n * TShape.Pass() + i]);
                    for (int r = 0; r < TShape.Rows(); r++)
                    {
                        int at = (r * TShape.Passes() + n) * TShape.LaneDims();
                        if (r < rows)
                        {
                            float dot = qr[at] * kd[0];
                            for (int i = 1; i < TShape.LaneDims(); i++) dot += qr[at + i] * kd[i];
                            red[r] = n == 0 ? dot : red[r] + dot;
                        }
                    }
                }
            }
            for (int r = 0; r < TShape.Rows(); r++)
            {
                if (r < rows)       // uniform across the block, so every lane of a warp takes the shuffles together
                {
                    float x = red[r];
                    x += Warp.ShuffleXor(x, 16);
                    x += Warp.ShuffleXor(x, 8);
                    x += Warp.ShuffleXor(x, 4);
                    x += Warp.ShuffleXor(x, 2);
                    x += Warp.ShuffleXor(x, 1);
                    red[r] = x;
                }
            }
            for (int r = 0; r < TShape.Rows(); r++)
            {
                if (lane == r && r < rows)
                {
                    int qPos = firstPos + r / gqaGroup;
                    bool valid = step < steps && (causal == 0 || key <= qPos) && key > qPos - window;
                    sc[r * SkChunk + j] = valid ? red[r] : -1e30f;
                }
            }
        }
        Group.Barrier();

        // Per row: the chunk's max, then the weights exp(score - max) and their sum.
        if (tid < rows)
        {
            float m = -1e30f;
            for (int j = 0; j < SkChunk; j++) m = MathF.Max(m, sc[tid * SkChunk + j]);
            float l = 0f;
            for (int j = 0; j < SkChunk; j++)
            {
                float w = m > -1e29f ? IntrinsicMath.Fast.Exp(sc[tid * SkChunk + j] - m) : 0f;
                sc[tid * SkChunk + j] = w;
                l += w;
            }
            rowM[tid] = m;
            rowL[tid] = l;
        }
        Group.Barrier();

        // V: this thread's dims (one per pass), summed over the chunk's keys for every row.
        var acc = new float[SkMaxRows];
        for (int r = 0; r < SkMaxRows; r++) acc[r] = 0f;
        for (int j = 0; j < SkChunk; j++)
        {
            int step = split * SkChunk + j;
            if (step < steps)
            {
                int vBase = kvHead * kvHeadStride + TKeys.Slot(TKeys.Key(list, keyRow, keyShift, blocks, firstPos, step), lastSlot) * kvTokenStride + tid;
                for (int n = 0; n < TShape.Passes(); n++)
                {
                    float vv = PrecisionConvert.ConvertToSingle(V[vBase + n * TShape.Pass()]);
                    for (int r = 0; r < TShape.Rows(); r++)
                        if (r < rows) acc[r * TShape.Passes() + n] = float.MultiplyAddEstimate(sc[r * SkChunk + j], vv, acc[r * TShape.Passes() + n]);
                }
            }
        }
        int first = (set * nSplits + split) * rows;
        for (int r = 0; r < TShape.Rows(); r++)
            if (r < rows)
                for (int n = 0; n < TShape.Passes(); n++) partials[(first + r) * (TShape.Dim() + 2) + n * TShape.Pass() + tid] = acc[r * TShape.Passes() + n];
        if (tid < rows)
        {
            int b = (first + tid) * (TShape.Dim() + 2) + TShape.Dim();
            partials[b] = rowM[tid];
            partials[b + 1] = rowL[tid];
        }
    }

    private static void SplitKvCombineImpl<TShape, TKeys>(ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p,
        ArrayView1D<float, Stride1D.Dense> sinks) where TShape : struct, ISplitShape where TKeys : struct, IKeyOrder
        => SplitKvCombineBody<TShape, TKeys>(partials, output, p, sinks);

    /// <summary>Pass 2: one block per (head, query); merges the key chunks, and the head's sink if it has one, with a log-sum-exp rescale and writes the output (layout flags as the other kernels).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SplitKvCombineBody<TShape, TKeys>(ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p,
        ArrayView1D<float, Stride1D.Dense> sinks)
        where TShape : struct, ISplitShape where TKeys : struct, IKeyOrder
    {
        int BH = p[0], SQ = p[1];
        int gqaGroup = p[8];
        int nSplits = p[14];
        int setQueries = TKeys.SharedBy(SQ);
        int rows = setQueries * gqaGroup;
        int g = Grid.IdxX;
        int bh = g / SQ;
        int sq = g % SQ;
        int set = sq / setQueries * (BH / gqaGroup) + bh / gqaGroup;
        int r = sq % setQueries * gqaGroup + bh % gqaGroup;
        int d = Group.IdxX;

        float maxM = -1e30f;
        for (int sp = 0; sp < nSplits; sp++)
            maxM = MathF.Max(maxM, partials[((set * nSplits + sp) * rows + r) * (TShape.Dim() + 2) + TShape.Dim()]);
        float L = 0f;
        int sinkCount = p[9];
        if (sinkCount > 0)
        {
            float sink = sinks[bh % sinkCount];
            maxM = MathF.Max(maxM, sink);
            L = IntrinsicMath.Fast.Exp(sink - maxM);
        }
        var A = new float[2];
        A[0] = 0f; A[1] = 0f;
        for (int sp = 0; sp < nSplits; sp++)
        {
            int b = ((set * nSplits + sp) * rows + r) * (TShape.Dim() + 2);
            float m = partials[b + TShape.Dim()];
            float w = m > -1e29f ? IntrinsicMath.Fast.Exp(m - maxM) : 0f;
            L = float.MultiplyAddEstimate(partials[b + TShape.Dim() + 1], w, L);
            for (int n = 0; n < TShape.Passes(); n++) A[n] = float.MultiplyAddEstimate(partials[b + n * TShape.Pass() + d], w, A[n]);
        }
        int oBase = p[11] == 1 ? (sq * BH + bh) * TShape.Dim() : (bh * SQ + sq) * TShape.Dim();
        for (int n = 0; n < TShape.Passes(); n++) output[oBase + n * TShape.Pass() + d] = A[n] / (L + 1e-10f);
    }
}
