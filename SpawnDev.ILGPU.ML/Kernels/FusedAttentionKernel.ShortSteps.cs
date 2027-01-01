using ILGPU;
using ILGPU.Runtime;
using System.Runtime.CompilerServices;
using W16 = SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.W16;
using F4 = SpawnDev.ILGPU.ML.Kernels.Vec4LoadMatMul.F4;

namespace SpawnDev.ILGPU.ML.Kernels;

// A decode step over a short context (2026-12-29). With chunks of 64 keys (FusedAttentionKernel.SplitKeys.cs) a step is a few dozen groups on a card that runs a thousand, and each of them waits in a row: a thread
// for the words of its key eight times, a thread for a row's 64 scores one after the other, a thread for the values of 64 keys sixteen times. MEASURED (attention_step_bench.cs, RTX 4070, bf16): 48 us for 64 keys of
// Gemma 4 E2B, 51 for 512; the data are read in 1. Here a chunk is 16 keys, four threads share a key and four a row's scores, and a thread asks for all it needs in one or two goes. The partial results are laid out as
// those of the larger chunks, and the same kernel merges them. No subgroups, no barrier in a loop, no array in a thread: it runs wherever the other one does.
public partial class FusedAttentionKernel
{
    /// <summary>The longest context whose decode steps are cut into chunks of 16 keys instead of 64; as <see cref="SplitKeysMinKeys"/> it goes by the keys the launch is made for (on WebGPU the store's room, in a recorded
    /// step the keys it is to serve). 0: none; below 0 (the default): 1,024 keys, 32,768 on WebGPU with an NVIDIA chip (<see cref="ShortKeysInBrowser"/>), and any length on CUDA for heads that <see cref="LongSteps"/> does not take. Env GGUF_ATTN_SHORT_KEYS.
    /// MEASURED (the same bench, 2026-12-29): up to 512 keys 0.4 to 0.85 of the time (Gemma 4 E2B 47 -> 27 us, Gemma 3 4B 32 -> 22), 1,024 keys the same, 4,096 keys up to 1.5 times as long. Since the
    /// merging kernel has groups of its own size on CUDA (<see cref="MergeGroup"/>, 2026-12-30), both kernels of a layer of Qwen3-VL 4B: 4,000 keys 81 -> 52 us, 8,000 167 -> 112, 16,000 344 -> 226, 30,000 641 -> 421.
    /// In Chrome (RTX 4070, Gemma 4 E2B, a layer over the whole context, both kernels, 2026-12-30): 300 keys 82 -> 22 us, with room for 8,192 as for 32,768; 20,000 268 -> 211 (with <see cref="MergeAhead"/>). The limit is there
    /// because the partial results take four times the memory: 34 MB for these heads at 32,768 keys.</summary>
    public static int ShortStepKeys = int.TryParse(Environment.GetEnvironmentVariable("GGUF_ATTN_SHORT_KEYS"), out var shortKeys) ? shortKeys : -1;
    /// <summary>The same for a browser, by the name it gives the chip. A recorded step launches chunks for all the room its store has, and only a large card launches empty ones for next to nothing. MEASURED (Worf, 2026-12-31, a model of 260K weights, room for
    /// about 2,048 keys) with 1,024 here / 32,768: Chrome's software chip writes 137 / 19 letters in the same time (one run each), an Intel HD 620 29, 29, 29 / 31, 25, 25 tokens a second by turns. NOT MEASURED: Apple, AMD, RTX 20 and 30.</summary>
    internal static int ShortKeysInBrowser(string? architecture) => FusedDequantMatMul.PacksByItself(architecture) ? 32768 : 1024;
    private const int StShortKeys = 16;      // keys of a short chunk: four threads of its 64 a key, or a row
    private const int StValuesAhead = 8;     // values a thread asks for together

    private static void ShortKeysImpl<TWord, TKeys>(ArrayView<F4> Q, ArrayView<W16> K, ArrayView<W16> V, ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<int, Stride1D.Dense> p, int sliceFirst, int chunks,
        int together, int wanted) where TWord : struct, IStoreWord where TKeys : struct, IKeyOrder
        => ShortKeysBody<TWord, TKeys>(Q, K, V, partials, p, partials, sliceFirst, chunks, together, wanted);
    private static void ShortKeysListedImpl<TWord>(ArrayView<F4> Q, ArrayView<W16> K, ArrayView<W16> V, ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<int, Stride1D.Dense> p,
        ArrayView1D<float, Stride1D.Dense> list, int sliceFirst, int chunks, int together, int wanted) where TWord : struct, IStoreWord
        => ShortKeysBody<TWord, ListedKeys>(Q, K, V, partials, p, list, sliceFirst, chunks, together, wanted);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static W16 OrZero(W16 w, int mask) => new W16 { a = w.a & mask, b = w.b & mask, c = w.c & mask, d = w.d & mask };

    /// <summary>Pass 1 over chunks of 16 keys: the same parameters, the same results a chunk as <see cref="SplitKeysBody"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ShortKeysBody<TWord, TKeys>(ArrayView<F4> Q, ArrayView<W16> K, ArrayView<W16> V, ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<int, Stride1D.Dense> p,
        ArrayView1D<float, Stride1D.Dense> list, int sliceFirst, int chunks, int together, int wanted) where TWord : struct, IStoreWord where TKeys : struct, IKeyOrder
    {
        int BH = p[0], SQ = p[1], D = p[3], causal = p[5], window = p[6], kvOffset = p[7], kvFirst = p[13], qFirst = p[12];
        float scale = Interop.IntAsFloat((uint)p[4]);
        int steps = TKeys.Steps(p[2], kvOffset + SQ);
        int keyBudget = TKeys.Param(p, 15), keyShift = TKeys.Param(p, 16), lastSlot = TKeys.Param(p, 17);

        int kvHeads = BH / p[8], parts = BH / together, setQueries = SetQueries<TKeys>(SQ, together);
        int set = Grid.IdxX / chunks, chunk = Grid.IdxX % chunks, part = set % parts, kvHead = part / (parts / kvHeads), firstQuery = sliceFirst + set / parts * setQueries;
        int rows = IntrinsicMath.Min(SQ - firstQuery, setQueries) * together;
        int tid = Group.IdxX, quarter = tid & 3;
        int words = D / TWord.Values(), tokenWords = kvFirst == 1 ? kvHeads * words : words;            // in units of 16 bytes
        int headAt = kvHead * (kvFirst == 1 ? words : p[10] / TWord.Values());
        int firstPos = kvOffset + firstQuery, keyRow = firstQuery * keyBudget, blocks = TKeys.Blocks(keyBudget, keyShift, firstPos);
        int firstStep = chunk * StShortKeys, keys = IntrinsicMath.Max(IntrinsicMath.Min(steps - firstStep, StShortKeys), 0), lastStep = firstStep + IntrinsicMath.Max(keys - 1, 0);      // 0: the context ends before this chunk
        int live = keys > 0 ? rows : 0;                                 // an empty chunk has nothing to do and nothing to write: the merging kernel does not read it

        var dots = SharedMemory.Allocate<float>(StMaxRows * StKeys);        // [row][key][quarter of the key's words]
        var weights = SharedMemory.Allocate<float>(StMaxRows * StShortKeys);
        var top = SharedMemory.Allocate<float>(StMaxRows * 4);              // [row][four keys], as the sums
        var sums = SharedMemory.Allocate<float>(StMaxRows * 4);

        // 1. Every fourth word of a key against the rows, four at a time
        bool scores = (tid >> 2) < keys;
        int kAt = 0;
        if (scores) kAt = headAt + TKeys.Slot(TKeys.Key(list, keyRow, keyShift, blocks, firstPos, firstStep + (tid >> 2)), lastSlot) * tokenWords;
        for (int r0 = 0; r0 < live; r0 += 4)
        {
            float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
            if (scores)
            {
                int q0 = RowAt(r0, rows, firstQuery, part, together, BH, SQ, D, qFirst), q1 = RowAt(r0 + 1, rows, firstQuery, part, together, BH, SQ, D, qFirst);
                int q2 = RowAt(r0 + 2, rows, firstQuery, part, together, BH, SQ, D, qFirst), q3 = RowAt(r0 + 3, rows, firstQuery, part, together, BH, SQ, D, qFirst);
                for (int w = quarter; w < words; w += 16)       // four words together; one past the end counts as zeros
                {
                    int i1 = IntrinsicMath.Min(w + 4, words - 1), i2 = IntrinsicMath.Min(w + 8, words - 1), i3 = IntrinsicMath.Min(w + 12, words - 1);
                    W16 k0 = K.AsAligned16()[kAt + w], k1 = K.AsAligned16()[kAt + i1], k2 = K.AsAligned16()[kAt + i2], k3 = K.AsAligned16()[kAt + i3];
                    AddDots<TWord>(Q, k0, w, q0, q1, q2, q3, ref s0, ref s1, ref s2, ref s3);
                    AddDots<TWord>(Q, OrZero(k1, (w + 4 - words) >> 31), i1, q0, q1, q2, q3, ref s0, ref s1, ref s2, ref s3);
                    AddDots<TWord>(Q, OrZero(k2, (w + 8 - words) >> 31), i2, q0, q1, q2, q3, ref s0, ref s1, ref s2, ref s3);
                    AddDots<TWord>(Q, OrZero(k3, (w + 12 - words) >> 31), i3, q0, q1, q2, q3, ref s0, ref s1, ref s2, ref s3);
                }
            }
            dots[r0 * StKeys + tid] = s0; dots[(r0 + 1) * StKeys + tid] = s1; dots[(r0 + 2) * StKeys + tid] = s2; dots[(r0 + 3) * StKeys + tid] = s3;
        }
        Group.Barrier();

        // 2. Four threads a row, four keys each: the scores and their max; then the weights exp(score - the row's max) and their sums
        int row = tid >> 2, j0 = quarter * 4;
        float a0 = -1e30f, a1 = -1e30f, a2 = -1e30f, a3 = -1e30f;
        if (row < live)
        {
            int at = row * StKeys + j0 * 4, qPos = firstPos + row / together;
            float d0 = dots[at] + dots[at + 1] + dots[at + 2] + dots[at + 3], d1 = dots[at + 4] + dots[at + 5] + dots[at + 6] + dots[at + 7];
            float d2 = dots[at + 8] + dots[at + 9] + dots[at + 10] + dots[at + 11], d3 = dots[at + 12] + dots[at + 13] + dots[at + 14] + dots[at + 15];
            int k0 = TKeys.Key(list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(firstStep + j0, lastStep)), k1 = TKeys.Key(list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(firstStep + j0 + 1, lastStep));
            int k2 = TKeys.Key(list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(firstStep + j0 + 2, lastStep)), k3 = TKeys.Key(list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(firstStep + j0 + 3, lastStep));
            a0 = Seen(j0 < keys, causal, k0, qPos, window) ? d0 * scale : -1e30f; a1 = Seen(j0 + 1 < keys, causal, k1, qPos, window) ? d1 * scale : -1e30f;
            a2 = Seen(j0 + 2 < keys, causal, k2, qPos, window) ? d2 * scale : -1e30f; a3 = Seen(j0 + 3 < keys, causal, k3, qPos, window) ? d3 * scale : -1e30f;
        }
        top[tid] = MathF.Max(MathF.Max(a0, a1), MathF.Max(a2, a3));
        Group.Barrier();
        float m = MathF.Max(MathF.Max(top[row * 4], top[row * 4 + 1]), MathF.Max(top[row * 4 + 2], top[row * 4 + 3]));
        float w0 = 0f, w1 = 0f, w2 = 0f, w3 = 0f;
        if (m > -1e29f) { w0 = IntrinsicMath.Fast.Exp(a0 - m); w1 = IntrinsicMath.Fast.Exp(a1 - m); w2 = IntrinsicMath.Fast.Exp(a2 - m); w3 = IntrinsicMath.Fast.Exp(a3 - m); }
        weights[row * StShortKeys + j0] = w0; weights[row * StShortKeys + j0 + 1] = w1; weights[row * StShortKeys + j0 + 2] = w2; weights[row * StShortKeys + j0 + 3] = w3;
        sums[tid] = w0 + w1 + w2 + w3;
        Group.Barrier();

        // 3. V: this thread's 16 bytes of every key, for the rows, four at a time; of wide heads the thread has every 64th word. A key past the last one weighs nothing
        int first = Grid.IdxX * setQueries * together, valueWords = wanted / TWord.Values();
        for (int mine = tid; mine < valueWords; mine += StKeys)
        {
            for (int r0 = 0; r0 < live; r0 += 4)
            {
                F4 x0 = default, x1 = default, x2 = default, x3 = default, y0 = default, y1 = default, y2 = default, y3 = default;
                for (int j = 0; j < keys; j += StValuesAhead)
                {
                    int s = firstStep + j;
                    W16 v0 = ValueAt<TKeys>(V, list, keyRow, keyShift, blocks, firstPos, s, lastSlot, tokenWords, headAt + mine);
                    W16 v1 = ValueAt<TKeys>(V, list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(s + 1, lastStep), lastSlot, tokenWords, headAt + mine);
                    W16 v2 = ValueAt<TKeys>(V, list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(s + 2, lastStep), lastSlot, tokenWords, headAt + mine);
                    W16 v3 = ValueAt<TKeys>(V, list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(s + 3, lastStep), lastSlot, tokenWords, headAt + mine);
                    W16 v4 = ValueAt<TKeys>(V, list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(s + 4, lastStep), lastSlot, tokenWords, headAt + mine);
                    W16 v5 = ValueAt<TKeys>(V, list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(s + 5, lastStep), lastSlot, tokenWords, headAt + mine);
                    W16 v6 = ValueAt<TKeys>(V, list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(s + 6, lastStep), lastSlot, tokenWords, headAt + mine);
                    W16 v7 = ValueAt<TKeys>(V, list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(s + 7, lastStep), lastSlot, tokenWords, headAt + mine);
                    int g0 = r0 * StShortKeys + j, g1 = IntrinsicMath.Min(r0 + 1, rows - 1) * StShortKeys + j, g2 = IntrinsicMath.Min(r0 + 2, rows - 1) * StShortKeys + j, g3 = IntrinsicMath.Min(r0 + 3, rows - 1) * StShortKeys + j;
                    AddValue<TWord>(v0, weights[g0], weights[g1], weights[g2], weights[g3], ref x0, ref x1, ref x2, ref x3, ref y0, ref y1, ref y2, ref y3);
                    AddValue<TWord>(v1, weights[g0 + 1], weights[g1 + 1], weights[g2 + 1], weights[g3 + 1], ref x0, ref x1, ref x2, ref x3, ref y0, ref y1, ref y2, ref y3);
                    AddValue<TWord>(v2, weights[g0 + 2], weights[g1 + 2], weights[g2 + 2], weights[g3 + 2], ref x0, ref x1, ref x2, ref x3, ref y0, ref y1, ref y2, ref y3);
                    AddValue<TWord>(v3, weights[g0 + 3], weights[g1 + 3], weights[g2 + 3], weights[g3 + 3], ref x0, ref x1, ref x2, ref x3, ref y0, ref y1, ref y2, ref y3);
                    AddValue<TWord>(v4, weights[g0 + 4], weights[g1 + 4], weights[g2 + 4], weights[g3 + 4], ref x0, ref x1, ref x2, ref x3, ref y0, ref y1, ref y2, ref y3);
                    AddValue<TWord>(v5, weights[g0 + 5], weights[g1 + 5], weights[g2 + 5], weights[g3 + 5], ref x0, ref x1, ref x2, ref x3, ref y0, ref y1, ref y2, ref y3);
                    AddValue<TWord>(v6, weights[g0 + 6], weights[g1 + 6], weights[g2 + 6], weights[g3 + 6], ref x0, ref x1, ref x2, ref x3, ref y0, ref y1, ref y2, ref y3);
                    AddValue<TWord>(v7, weights[g0 + 7], weights[g1 + 7], weights[g2 + 7], weights[g3 + 7], ref x0, ref x1, ref x2, ref x3, ref y0, ref y1, ref y2, ref y3);
                }
                int at = (first + r0) * (D + 2) + mine * TWord.Values();
                Put(partials, at, x0);
                if (r0 + 1 < rows) Put(partials, at + (D + 2), x1);
                if (r0 + 2 < rows) Put(partials, at + 2 * (D + 2), x2);
                if (r0 + 3 < rows) Put(partials, at + 3 * (D + 2), x3);
                if (TWord.Values() == 8)
                {
                    Put(partials, at + 4, y0);
                    if (r0 + 1 < rows) Put(partials, at + 4 + (D + 2), y1);
                    if (r0 + 2 < rows) Put(partials, at + 4 + 2 * (D + 2), y2);
                    if (r0 + 3 < rows) Put(partials, at + 4 + 3 * (D + 2), y3);
                }
            }
        }
        if (quarter == 0 && row < live)
        {
            int at = (first + row) * (D + 2) + D;
            partials[at] = m;
            partials[at + 1] = sums[tid] + sums[tid + 1] + sums[tid + 2] + sums[tid + 3];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static W16 ValueAt<TKeys>(ArrayView<W16> V, ArrayView1D<float, Stride1D.Dense> list, int keyRow, int keyShift, int blocks, int firstPos, int step, int lastSlot, int tokenWords, int at) where TKeys : struct, IKeyOrder
        => V.AsAligned16()[at + TKeys.Slot(TKeys.Key(list, keyRow, keyShift, blocks, firstPos, step), lastSlot) * tokenWords];

    /// <summary>16 bytes of a value times the weights of four rows.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddValue<TWord>(W16 v, float w0, float w1, float w2, float w3, ref F4 x0, ref F4 x1, ref F4 x2, ref F4 x3, ref F4 y0, ref F4 y1, ref F4 y2, ref F4 y3) where TWord : struct, IStoreWord
    {
        var x = TWord.First(v);
        x0 = AddTimes(x0, x, w0); x1 = AddTimes(x1, x, w1); x2 = AddTimes(x2, x, w2); x3 = AddTimes(x3, x, w3);
        if (TWord.Values() == 8)
        {
            var y = TWord.Second(v);
            y0 = AddTimes(y0, y, w0); y1 = AddTimes(y1, y, w1); y2 = AddTimes(y2, y, w2); y3 = AddTimes(y3, y, w3);
        }
    }
}
