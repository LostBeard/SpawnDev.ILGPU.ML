using ILGPU;
using ILGPU.Runtime;
using System.Runtime.CompilerServices;
using W16 = SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.W16;
using F4 = SpawnDev.ILGPU.ML.Kernels.Vec4LoadMatMul.F4;

namespace SpawnDev.ILGPU.ML.Kernels;

// A decode step over a long context on CUDA (2026-12-30). The chunks of 16 keys (FusedAttentionKernel.ShortSteps.cs) wait little, but each writes a result a row that the merging kernel reads again: with 32 heads of 128 and
// 4,000 keys that is 8 MB beside the 16 MB of K and V, and only as many of their 64 threads read V as a head has words. Here a chunk is 64 keys and a group 128 threads, all of which read K and all of which read V: eight lanes
// share a key and ask for neighbouring words, 128 / words threads a word of the values; a warp adds up their sums. The results a chunk are laid out as those of the other two kernels, and the same kernel merges them.
public partial class FusedAttentionKernel
{
    /// <summary>CUDA: a decode step in chunks of 64 keys has 128 threads a group where the heads have 8, 16, 32 or 64 words of 16 bytes. Env GGUF_ATTN_LONG_STEPS=0 is the A/B: chunks of 16 keys at every length.
    /// MEASURED 2026-12-30 (RTX 4070, Qwen3 4B Q4_K_M, recorded steps in a cache of 8,192, both kernels of a layer, chunks of 16 -> these): 1,000 tokens 17.6 -> 15.6 us, 1,500 24.0 -> 22.1, 2,500 36.5 -> 29.1, 4,000 58.1 -> 42.9,
    /// 7,500 102.9 -> 79.4; writing behind 4,000 tokens 108.6 -> 119.0 a second. Reading the 16 MB of K and V alone takes about 36. Launches made for up to 1,024 keys: as fast or up to 5 us slower (Gemma 4 E2B, 8 groups), so those stay.
    /// With two threads a key, each on its own cache line, the first kernel took 48.0 us instead of 38.8 at 4,000.</summary>
    internal static bool LongSteps = Environment.GetEnvironmentVariable("GGUF_ATTN_LONG_STEPS") != "0";
    /// <summary>Attentions of this instance that ran on them (tests).</summary>
    internal long LongStepCalls { get; private set; }
    private const int StLongThreads = 128;

    private bool LongStepFits(int words) => LongSteps && _accelerator.AcceleratorType == AcceleratorType.Cuda && words is 8 or 16 or 32 or 64 && _accelerator.WarpSize == 32;

    private static void LongKeysImpl<TWord, TKeys>(ArrayView<F4> Q, ArrayView<W16> K, ArrayView<W16> V, ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<int, Stride1D.Dense> p, int sliceFirst, int chunks,
        int together, int wanted) where TWord : struct, IStoreWord where TKeys : struct, IKeyOrder
        => LongKeysBody<TWord, TKeys>(Q, K, V, partials, p, partials, sliceFirst, chunks, together, wanted);
    private static void LongKeysListedImpl<TWord>(ArrayView<F4> Q, ArrayView<W16> K, ArrayView<W16> V, ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<int, Stride1D.Dense> p,
        ArrayView1D<float, Stride1D.Dense> list, int sliceFirst, int chunks, int together, int wanted) where TWord : struct, IStoreWord
        => LongKeysBody<TWord, ListedKeys>(Q, K, V, partials, p, list, sliceFirst, chunks, together, wanted);

    /// <summary>Pass 1 over chunks of 64 keys with 128 threads: the same parameters, the same results a chunk as <see cref="SplitKeysBody"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void LongKeysBody<TWord, TKeys>(ArrayView<F4> Q, ArrayView<W16> K, ArrayView<W16> V, ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<int, Stride1D.Dense> p,
        ArrayView1D<float, Stride1D.Dense> list, int sliceFirst, int chunks, int together, int wanted) where TWord : struct, IStoreWord where TKeys : struct, IKeyOrder
    {
        int BH = p[0], SQ = p[1], D = p[3], causal = p[5], window = p[6], kvOffset = p[7], kvFirst = p[13], qFirst = p[12];
        float scale = Interop.IntAsFloat((uint)p[4]);
        int steps = TKeys.Steps(p[2], kvOffset + SQ);
        int keyBudget = TKeys.Param(p, 15), keyShift = TKeys.Param(p, 16), lastSlot = TKeys.Param(p, 17);

        int kvHeads = BH / p[8], parts = BH / together, setQueries = SetQueries<TKeys>(SQ, together);
        int set = Grid.IdxX / chunks, chunk = Grid.IdxX % chunks, part = set % parts, kvHead = part / (parts / kvHeads), firstQuery = sliceFirst + set / parts * setQueries;
        int rows = IntrinsicMath.Min(SQ - firstQuery, setQueries) * together;
        int tid = Group.IdxX, words = D / TWord.Values(), tokenWords = kvFirst == 1 ? kvHeads * words : words;            // in units of 16 bytes
        int headAt = kvHead * (kvFirst == 1 ? words : p[10] / TWord.Values());
        int firstPos = kvOffset + firstQuery, keyRow = firstQuery * keyBudget, blocks = TKeys.Blocks(keyBudget, keyShift, firstPos);
        int firstStep = chunk * StKeys, keys = IntrinsicMath.Min(steps - firstStep, StKeys), lastStep = firstStep + keys - 1;
        if (keys <= 0) return;                                          // the context ends before this chunk (for the whole group): the merging kernel does not read it

        var sc = SharedMemory.Allocate<float>(StMaxRows * StKeys);          // [row][key]: the dot products, then the scores, then the weights
        var top = SharedMemory.Allocate<float>(StMaxRows * 8);              // [row][eight keys], as the sums
        var sums = SharedMemory.Allocate<float>(StMaxRows * 8);

        // 1. A warp has 16 of the keys, eight lanes a key, four keys a lane: the lanes ask for neighbouring words, so that an instruction touches four cache lines and not one a lane. Their sums are added up within the warp
        int lane = tid & 31, col = lane & 7, keyAt = (tid >> 5) * 16 + (lane >> 3), each = words >> 3;       // each: words of a key a lane has
        int ka = KeyAt<TKeys>(list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(firstStep + keyAt, lastStep), lastSlot, tokenWords, headAt + col), kb = KeyAt<TKeys>(list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(firstStep + keyAt + 4, lastStep), lastSlot, tokenWords, headAt + col);
        int kc = KeyAt<TKeys>(list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(firstStep + keyAt + 8, lastStep), lastSlot, tokenWords, headAt + col), kd = KeyAt<TKeys>(list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(firstStep + keyAt + 12, lastStep), lastSlot, tokenWords, headAt + col);
        for (int r0 = 0; r0 < rows; r0 += 4)
        {
            F4 da = default, db = default, dc = default, dd = default;      // a key each, of four rows
            int q0 = RowAt(r0, rows, firstQuery, part, together, BH, SQ, D, qFirst), q1 = RowAt(r0 + 1, rows, firstQuery, part, together, BH, SQ, D, qFirst);
            int q2 = RowAt(r0 + 2, rows, firstQuery, part, together, BH, SQ, D, qFirst), q3 = RowAt(r0 + 3, rows, firstQuery, part, together, BH, SQ, D, qFirst);
            for (int n = 0; n < each; n += 2)       // two words of each key together
            {
                int w = 8 * n, w2 = 8 * IntrinsicMath.Min(n + 1, each - 1), mask = (n + 1 - each) >> 31;
                W16 a0 = K.AsAligned16()[ka + w], b0 = K.AsAligned16()[kb + w], c0 = K.AsAligned16()[kc + w], d0 = K.AsAligned16()[kd + w];
                W16 a1 = K.AsAligned16()[ka + w2], b1 = K.AsAligned16()[kb + w2], c1 = K.AsAligned16()[kc + w2], d1 = K.AsAligned16()[kd + w2];
                AddDots<TWord>(Q, a0, col + w, q0, q1, q2, q3, ref da.A, ref da.B, ref da.C, ref da.D); AddDots<TWord>(Q, b0, col + w, q0, q1, q2, q3, ref db.A, ref db.B, ref db.C, ref db.D);
                AddDots<TWord>(Q, c0, col + w, q0, q1, q2, q3, ref dc.A, ref dc.B, ref dc.C, ref dc.D); AddDots<TWord>(Q, d0, col + w, q0, q1, q2, q3, ref dd.A, ref dd.B, ref dd.C, ref dd.D);
                AddDots<TWord>(Q, OrZero(a1, mask), col + w2, q0, q1, q2, q3, ref da.A, ref da.B, ref da.C, ref da.D); AddDots<TWord>(Q, OrZero(b1, mask), col + w2, q0, q1, q2, q3, ref db.A, ref db.B, ref db.C, ref db.D);
                AddDots<TWord>(Q, OrZero(c1, mask), col + w2, q0, q1, q2, q3, ref dc.A, ref dc.B, ref dc.C, ref dc.D); AddDots<TWord>(Q, OrZero(d1, mask), col + w2, q0, q1, q2, q3, ref dd.A, ref dd.B, ref dd.C, ref dd.D);
            }
            for (int off = 4; off > 0; off >>= 1) { da = PlusLane(da, off); db = PlusLane(db, off); dc = PlusLane(dc, off); dd = PlusLane(dd, off); }
            if (col < 4)
            {
                var dots = col == 0 ? da : col == 1 ? db : col == 2 ? dc : dd; int at = keyAt + 4 * col;
                sc[r0 * StKeys + at] = dots.A; sc[(r0 + 1) * StKeys + at] = dots.B; sc[(r0 + 2) * StKeys + at] = dots.C; sc[(r0 + 3) * StKeys + at] = dots.D;
            }
        }
        Group.Barrier();

        // 2. Eight threads a row, eight keys each: the scores and their max; then the weights exp(score - the row's max) and their sums
        int row = tid >> 3, j0 = (tid & 7) * 8, own = row * StKeys + j0; float most = -1e30f;
        if (row < rows)
        {
            int qPos = firstPos + row / together;
            for (int j = 0; j < 8; j++)
            {
                int key = TKeys.Key(list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(firstStep + j0 + j, lastStep));
                float s = Seen(j0 + j < keys, causal, key, qPos, window) ? sc[own + j] * scale : -1e30f;
                sc[own + j] = s; most = MathF.Max(most, s);
            }
        }
        top[tid] = most;
        Group.Barrier();
        int eight = row * 8;
        float m = MathF.Max(MathF.Max(MathF.Max(top[eight], top[eight + 1]), MathF.Max(top[eight + 2], top[eight + 3])), MathF.Max(MathF.Max(top[eight + 4], top[eight + 5]), MathF.Max(top[eight + 6], top[eight + 7]))), sum = 0f;
        if (row < rows)
        {
            for (int j = 0; j < 8; j++) { float w = m > -1e29f ? IntrinsicMath.Fast.Exp(sc[own + j] - m) : 0f; sc[own + j] = w; sum += w; }
        }
        sums[tid] = sum;
        Group.Barrier();

        // 3. V: a warp has a quarter of the words, 128 / words threads each, and each of those 64 / that many keys; the threads of a word add up their sums. A key past the last one weighs nothing
        int first = Grid.IdxX * setQueries * together, valueWords = wanted / TWord.Values(), shares = StLongThreads / words, share = lane & (shares - 1), mine = (tid >> 5) * (words >> 2) + lane / shares;
        int shareKeys = StKeys / shares, firstKey = share * shareKeys, endKey = IntrinsicMath.Min(firstKey + shareKeys, keys);
        for (int r0 = 0; r0 < rows; r0 += 4)
        {
            F4 x0 = default, x1 = default, x2 = default, x3 = default, y0 = default, y1 = default, y2 = default, y3 = default;
            int g0 = r0 * StKeys, g1 = IntrinsicMath.Min(r0 + 1, rows - 1) * StKeys, g2 = IntrinsicMath.Min(r0 + 2, rows - 1) * StKeys, g3 = IntrinsicMath.Min(r0 + 3, rows - 1) * StKeys;
            if (mine < valueWords)
            {
                for (int j = firstKey; j < endKey; j += StValuesAhead)
                {
                    int s = firstStep + j, last = firstStep + endKey - 1;
                    W16 v0 = ValueAt<TKeys>(V, list, keyRow, keyShift, blocks, firstPos, s, lastSlot, tokenWords, headAt + mine);
                    W16 v1 = ValueAt<TKeys>(V, list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(s + 1, last), lastSlot, tokenWords, headAt + mine);
                    W16 v2 = ValueAt<TKeys>(V, list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(s + 2, last), lastSlot, tokenWords, headAt + mine);
                    W16 v3 = ValueAt<TKeys>(V, list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(s + 3, last), lastSlot, tokenWords, headAt + mine);
                    W16 v4 = ValueAt<TKeys>(V, list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(s + 4, last), lastSlot, tokenWords, headAt + mine);
                    W16 v5 = ValueAt<TKeys>(V, list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(s + 5, last), lastSlot, tokenWords, headAt + mine);
                    W16 v6 = ValueAt<TKeys>(V, list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(s + 6, last), lastSlot, tokenWords, headAt + mine);
                    W16 v7 = ValueAt<TKeys>(V, list, keyRow, keyShift, blocks, firstPos, IntrinsicMath.Min(s + 7, last), lastSlot, tokenWords, headAt + mine);
                    AddKey<TWord>(sc, v0, j, endKey, g0, g1, g2, g3, ref x0, ref x1, ref x2, ref x3, ref y0, ref y1, ref y2, ref y3); AddKey<TWord>(sc, v1, j + 1, endKey, g0, g1, g2, g3, ref x0, ref x1, ref x2, ref x3, ref y0, ref y1, ref y2, ref y3);
                    AddKey<TWord>(sc, v2, j + 2, endKey, g0, g1, g2, g3, ref x0, ref x1, ref x2, ref x3, ref y0, ref y1, ref y2, ref y3); AddKey<TWord>(sc, v3, j + 3, endKey, g0, g1, g2, g3, ref x0, ref x1, ref x2, ref x3, ref y0, ref y1, ref y2, ref y3);
                    AddKey<TWord>(sc, v4, j + 4, endKey, g0, g1, g2, g3, ref x0, ref x1, ref x2, ref x3, ref y0, ref y1, ref y2, ref y3); AddKey<TWord>(sc, v5, j + 5, endKey, g0, g1, g2, g3, ref x0, ref x1, ref x2, ref x3, ref y0, ref y1, ref y2, ref y3);
                    AddKey<TWord>(sc, v6, j + 6, endKey, g0, g1, g2, g3, ref x0, ref x1, ref x2, ref x3, ref y0, ref y1, ref y2, ref y3); AddKey<TWord>(sc, v7, j + 7, endKey, g0, g1, g2, g3, ref x0, ref x1, ref x2, ref x3, ref y0, ref y1, ref y2, ref y3);
                }
            }
            for (int off = shares >> 1; off > 0; off >>= 1)      // every lane takes part
            {
                x0 = PlusLane(x0, off); x1 = PlusLane(x1, off); x2 = PlusLane(x2, off); x3 = PlusLane(x3, off);
                if (TWord.Values() == 8) { y0 = PlusLane(y0, off); y1 = PlusLane(y1, off); y2 = PlusLane(y2, off); y3 = PlusLane(y3, off); }
            }
            if (share == 0 && mine < valueWords)
            {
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
        if ((tid & 7) == 0 && row < rows)
        {
            int at = (first + row) * (D + 2) + D;
            partials[at] = m;
            partials[at + 1] = sums[tid] + sums[tid + 1] + sums[tid + 2] + sums[tid + 3] + (sums[tid + 4] + sums[tid + 5] + sums[tid + 6] + sums[tid + 7]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int KeyAt<TKeys>(ArrayView1D<float, Stride1D.Dense> list, int keyRow, int keyShift, int blocks, int firstPos, int step, int lastSlot, int tokenWords, int at) where TKeys : struct, IKeyOrder
        => at + TKeys.Slot(TKeys.Key(list, keyRow, keyShift, blocks, firstPos, step), lastSlot) * tokenWords;
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static F4 PlusLane(F4 x, int off) => new F4 { A = x.A + Warp.ShuffleXor(x.A, off), B = x.B + Warp.ShuffleXor(x.B, off), C = x.C + Warp.ShuffleXor(x.C, off), D = x.D + Warp.ShuffleXor(x.D, off) };

    /// <summary>16 bytes of key <paramref name="j"/>'s value times its weights in four rows, whose weights begin at g0 to g3; nothing from <paramref name="end"/> on.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddKey<TWord>(ArrayView<float> sc, W16 v, int j, int end, int g0, int g1, int g2, int g3, ref F4 x0, ref F4 x1, ref F4 x2, ref F4 x3, ref F4 y0, ref F4 y1, ref F4 y2, ref F4 y3) where TWord : struct, IStoreWord
    {
        int at = IntrinsicMath.Min(j, end - 1); bool there = j < end;
        AddValue<TWord>(v, there ? sc[g0 + at] : 0f, there ? sc[g1 + at] : 0f, there ? sc[g2 + at] : 0f, there ? sc[g3 + at] : 0f, ref x0, ref x1, ref x2, ref x3, ref y0, ref y1, ref y2, ref y3);
    }
}
