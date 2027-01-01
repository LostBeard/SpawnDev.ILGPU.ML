using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Which blocks of its context a position attends to (Qwen4's QSA; llama.cpp build_qsa_sel, MIT). Every complete block of <c>ratio</c> positions has one key: the
/// projection of the mean of its inputs (llama.cpp averages the projected keys: the same, the projection is linear), RMS-normed and rotated to the block's first position. A position p sees the (p + 1) / ratio blocks that end at or before it and keeps
/// the <c>budget</c> with the largest score, sum over the indexer heads of max(0, q . key) / sqrt(width); equal scores go to the lower block. The positions behind its last
/// complete block it always attends, so nothing here lists them.
/// <code>
///   Means       a step's inputs + the sum of the unfinished block's -> the mean input of each block the step completes (then projected, normed, rotated)
///   Carry       the sum of the inputs behind the last complete block, for the next step
///   Store       puts them where Select reads them
///   Select      queries, keys -> per query row the kept blocks, ascending
/// </code>
/// Reference: tools/qwen4exp-ref/qwen4exp_ref.py qsa_mask, equal to llama.cpp to 1.4e-4 in log-probability at 3,000 tokens on real weights.
/// </summary>
public sealed class SparseAttentionKernels(Accelerator accelerator)
{
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _means;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _carry;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>? _score;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _select;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _selectGroup;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _scoreGroup;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _store;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _meanOfOne;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _carryOne;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, float, int>? _storeOne;

    /// <summary>The scores <see cref="Select"/> needs room for: those of as many rows as fit <paramref name="most"/> (16 MB; a row at 128K tokens has 32,768), at least one row, in powers of two
    /// (the number of blocks grows with every fourth token: a buffer of its exact size would be a new one each time).</summary>
    public static int ScoreRoom(int rows, int blocks, int most = 4 << 20)
        => (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(Math.Min((long)rows * blocks, most), Math.Max(1, blocks)));

    /// <summary>The mean input [blocks, width] of the blocks <paramref name="first"/>.. that end inside this step. x: the step's inputs, its first row at position <paramref name="past"/>;
    /// sum: the summed inputs of the block that began before it (<see cref="Carry"/>).</summary>
    public void Means(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> sum, ArrayView1D<float, Stride1D.Dense> means, int first, int blocks, int past, int ratio, int width)
    {
        _means ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MeansImpl);
        _means(blocks * width, x, sum, means, first * ratio - past, ratio, width);
    }

    private static void MeansImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> sum, ArrayView1D<float, Stride1D.Dense> means, int start, int ratio, int width)
    {
        int row = start + i / width * ratio, d = i % width;                                 // the block's first row in this step; negative: it began before
        float s = row < 0 ? sum[d] : 0f;
        for (int r = Math.Max(row, 0); r < row + ratio; r++) s += x[r * width + d];
        means[i] = s / ratio;
    }

    /// <summary>Leaves in <paramref name="sum"/> [width] the summed inputs of the block that is unfinished after this step of <paramref name="seq"/> rows. After the <see cref="Means"/> that read it.</summary>
    public void Carry(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> sum, int seq, int past, int ratio, int width)
    {
        _carry ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(CarryImpl);
        _carry(width, x, sum, (past + seq) / ratio * ratio - past, seq, width);
    }

    private static void CarryImpl(Index1D d, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> sum, int start, int seq, int width)
    {
        float s = start < 0 ? sum[d] : 0f;
        for (int r = Math.Max(start, 0); r < seq; r++) s += x[r * width + d];
        sum[d] = s;
    }

    // ── One token, the same work at every position ──
    // A recorded step (WebGPUDecodeCapture) is one row of dispatches whose arguments may grow with the cursor and nothing else. So the key of the block the token stands in is made at every token, also while the block is
    // unfinished: the store then holds a key nobody reads yet (a query sees a block once its last token is there), and the last token writes the right one. The block's number is worked out in the kernels, from the cursor.

    /// <summary>The mean input [width] of the token's block so far: with the block's last token what <see cref="Means"/> gives.</summary>
    public void MeanOfOne(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> sum, ArrayView1D<float, Stride1D.Dense> mean, int past, int ratio, int width)
    {
        _meanOfOne ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(MeanOfOneImpl);
        _meanOfOne(width, x, sum, mean, past, ratio);
    }

    private static void MeanOfOneImpl(Index1D d, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> sum, ArrayView1D<float, Stride1D.Dense> mean, int past, int ratio)
    {
        float s = past % ratio == 0 ? 0f : sum[d];
        s += x[d];
        mean[d] = s / ratio;
    }

    /// <summary><see cref="Carry"/> after one token at position <paramref name="past"/>.</summary>
    public void CarryOne(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> sum, int past, int ratio, int width)
    {
        _carryOne ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(CarryOneImpl);
        _carryOne(width, x, sum, past, ratio);
    }

    private static void CarryOneImpl(Index1D d, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> sum, int past, int ratio)
    {
        float s = past % ratio == 0 ? 0f : sum[d];
        s += x[d];
        sum[d] = (past + 1) % ratio == 0 ? 0f : s;
    }

    /// <summary>The normed key [width] of the block of position <paramref name="past"/>, rotated as <see cref="RoPEKernel"/> rotates it (pairs half a rotation apart, the block's number for a position, frequencies times
    /// <paramref name="ratio"/>), into the store. <paramref name="shift"/>: what pictures before the block move its first token's position by.</summary>
    public void StoreOne(ArrayView1D<float, Stride1D.Dense> normed, ArrayView1D<float, Stride1D.Dense> keys, int past, int ratio, int width, int rotary, float ropeBase, int shift = 0)
    {
        _storeOne ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, float, int>(StoreOneImpl);
        _storeOne(width, normed, keys, past, ratio, width, rotary, ropeBase, shift);
    }

    private static void StoreOneImpl(Index1D k, ArrayView1D<float, Stride1D.Dense> normed, ArrayView1D<float, Stride1D.Dense> keys, int past, int ratio, int width, int rotary, float ropeBase, int shift)
    {
        int block = past / ratio, half = rotary / 2, i = k >= half ? k - half : k;
        float value = normed[k];
        if (k < rotary)
        {
            float turn = 1f / MathF.Pow(ropeBase, 2f * i / (float)rotary);
            float theta = shift == 0 ? block * turn / (1f / ratio) : (block * ratio + shift) * turn, cos = MathF.Cos(theta), sin = MathF.Sin(theta), a = normed[i], b = normed[i + half];
            value = k >= half ? a * sin + b * cos : a * cos - b * sin;
        }
        keys[KeyAt(block, k, width)] = value;
    }

    /// <summary>The store holds 32 blocks interleaved: value d of all 32, then value d + 1. Threads next to each other score blocks next to each other, so a warp reads one memory line at a time.
    /// Block after block they read 32 lines at once and long contexts ran at a tenth of the card's bandwidth.</summary>
    private const int Lanes = 32;
    private static int KeyAt(int block, int d, int width) => (block / Lanes * width + d) * Lanes + block % Lanes;

    /// <summary>The values a store for <paramref name="blocks"/> blocks needs.</summary>
    public static long StoreLength(int blocks, int width) => (long)((blocks + Lanes - 1) / Lanes) * Lanes * width;

    /// <summary>Puts the finished keys [blocks, width] of blocks <paramref name="first"/>.. into the store <see cref="Select"/> reads.</summary>
    public void Store(ArrayView1D<float, Stride1D.Dense> finished, ArrayView1D<float, Stride1D.Dense> keys, int first, int blocks, int width)
    {
        _store ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(StoreImpl);
        _store(blocks * width, finished, keys, first, width);
    }

    private static void StoreImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> finished, ArrayView1D<float, Stride1D.Dense> keys, int first, int width) => keys[KeyAt(first + i / width, i % width, width)] = finished[i];

    /// <summary>
    /// The kept blocks of <paramref name="rows"/> query rows at positions <paramref name="past"/>.., ascending, as whole numbers in <paramref name="lists"/> [rows, budget]. Only the first
    /// min(budget, (p + 1) / ratio) entries of a row are written. q: [rows, heads, width], normed and rotated; keys: the store, filled from block 0 on;
    /// scores: scratch of <see cref="ScoreRoom"/>.
    /// </summary>
    public void Select(ArrayView1D<float, Stride1D.Dense> q, ArrayView1D<float, Stride1D.Dense> keys, ArrayView1D<float, Stride1D.Dense> lists, ArrayView1D<float, Stride1D.Dense> scores,
        int rows, int past, int heads, int width, int ratio, int budget, int room = 0)
    {
        int blocks = room > 0 ? room : (past + rows) / ratio;                               // the last row sees this many; a recorded step launches for all the store has room for, and each row still looks at its own only
        if (blocks == 0) return;
        _score ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(ScoreImpl);
        int batch = (int)Math.Min(rows, scores.Length / blocks);
        if (batch == 0) throw new ArgumentException($"{scores.Length} scores of scratch for a row of {blocks} blocks", nameof(scores));
        bool groups = HyperConnectionKernels.UseGroups(accelerator), wide = groups && heads == ScoreHeads && width <= ScoreWidth;
        for (int at = 0; at < rows; at += batch)
        {
            int n = Math.Min(batch, rows - at);
            var qs = q.SubView((long)at * heads * width, (long)n * heads * width); var ls = lists.SubView((long)at * budget, (long)n * budget);
            if (wide)
            {
                _scoreGroup ??= accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(ScoreGroupImpl);
                _scoreGroup(new KernelConfig(n * ((blocks + SelectGroup - 1) / SelectGroup), SelectGroup), qs, keys, scores, blocks, width, past + at, ratio);
            }
            else _score(n * blocks, qs, keys, scores, blocks, heads, width, past + at, ratio);
            if (groups)
            {
                _selectGroup ??= accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(SelectGroupImpl);
                _selectGroup(new KernelConfig(n, SelectGroup), scores, ls, blocks, past + at, ratio, budget);
            }
            else
            {
                _select ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(SelectImpl);
                _select(n, scores, ls, blocks, past + at, ratio, budget);
            }
        }
    }

    // score[row, block]; blocks the row does not see stay 0 and are never read. The common factor 1 / sqrt(width) changes no order: left out.
    private static void ScoreImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> q, ArrayView1D<float, Stride1D.Dense> keys, ArrayView1D<float, Stride1D.Dense> score,
        int blocks, int heads, int width, int past, int ratio)
    {
        int row = i / blocks, block = i % blocks;
        float total = 0f;
        if (block < (past + row + 1) / ratio)
            for (int h = 0; h < heads; h++)
            {
                int qAt = (row * heads + h) * width;
                float dot = 0f;
                for (int d = 0; d < width; d++) dot = float.MultiplyAddEstimate(q[qAt + d], keys[KeyAt(block, d, width)], dot);
                if (dot > 0f) total += dot;
            }
        score[i] = total;
    }

    private const int ScoreHeads = 4, ScoreWidth = 128;

    // GPU backends, Qwen4's shape: a group takes one query row and 128 neighbouring blocks, a thread per block. The row's four queries are read once, into shared memory; a thread then
    // reads each key value once for all four heads.
    private static void ScoreGroupImpl(ArrayView1D<float, Stride1D.Dense> q, ArrayView1D<float, Stride1D.Dense> keys, ArrayView1D<float, Stride1D.Dense> score, int blocks, int width, int past, int ratio)
    {
        int runs = (blocks + SelectGroup - 1) / SelectGroup, row = Grid.IdxX / runs, tid = Group.IdxX, block = Grid.IdxX % runs * SelectGroup + tid;
        var sh = SharedMemory.Allocate<float>(ScoreHeads * ScoreWidth);
        int qAt = row * ScoreHeads * width, all = ScoreHeads * width;
        for (int i = tid; i < all; i += SelectGroup) sh[i] = q[qAt + i];
        Group.Barrier();
        if (block < blocks)
        {
            float a = 0f, b = 0f, c = 0f, e = 0f;
            if (block < (past + row + 1) / ratio)
                for (int d = 0; d < width; d++)
                {
                    float key = keys[KeyAt(block, d, width)];
                    a = float.MultiplyAddEstimate(sh[d], key, a); b = float.MultiplyAddEstimate(sh[width + d], key, b);
                    c = float.MultiplyAddEstimate(sh[2 * width + d], key, c); e = float.MultiplyAddEstimate(sh[3 * width + d], key, e);
                }
            score[row * blocks + block] = MathF.Max(a, 0f) + MathF.Max(b, 0f) + MathF.Max(c, 0f) + MathF.Max(e, 0f);
        }
    }

    // Scores are >= 0, so their bits order as they do. The cut is the largest number T with at least `budget` scores whose bits are >= T: found bit by bit, a count
    // over the row for each. Kept: every score above T, and of those equal to T the lowest blocks, as many as are left.
    private static void SelectImpl(Index1D row, ArrayView1D<float, Stride1D.Dense> score, ArrayView1D<float, Stride1D.Dense> lists, int blocks, int past, int ratio, int budget)
    {
        int seen = (past + row + 1) / ratio, sAt = row * blocks, lAt = row * budget;
        if (seen <= budget)
        {
            for (int b = 0; b < seen; b++) lists[lAt + b] = b;
            return;
        }
        int cut = 0;
        for (int bit = 30; bit >= 0; bit--)
        {
            int tryAt = cut | (1 << bit), count = 0;
            for (int b = 0; b < seen; b++) if (Bits(score[sAt + b]) >= tryAt) count++;
            if (count >= budget) cut = tryAt;
        }
        int above = 0;
        for (int b = 0; b < seen; b++) if (Bits(score[sAt + b]) > cut) above++;
        int ties = budget - above, n = 0;
        for (int b = 0; b < seen && n < budget; b++)
        {
            int s = Bits(score[sAt + b]);
            bool keep = s > cut;
            if (s == cut && ties > 0) { keep = true; ties--; }
            if (keep) { lists[lAt + n] = b; n++; }
        }
    }

    private static int Bits(float score) => (int)Interop.FloatAsInt(score);

    private const int SelectGroup = 128;

    // GPU backends: a group per row, each thread a run of neighbouring blocks. The cut's bits come four at a time: the scores that agree with it so far are counted by their next
    // four bits, and from the top down the counts say which four the budget-th score has. 8 rounds of 4 barriers; one bit at a time took 31 rounds.
    private static void SelectGroupImpl(ArrayView1D<float, Stride1D.Dense> score, ArrayView1D<float, Stride1D.Dense> lists, int blocks, int past, int ratio, int budget)
    {
        const int Bins = 16, Parts = 8;
        int row = Grid.IdxX, tid = Group.IdxX;
        int seen = (past + row + 1) / ratio, sAt = row * blocks, lAt = row * budget;
        int run = (seen + SelectGroup - 1) / SelectGroup, from = Math.Min(seen, tid * run), to = Math.Min(seen, from + run);
        bool choose = seen > budget;
        var sh = SharedMemory.Allocate<int>(Bins * SelectGroup);
        int cut = 0, left = budget;                                                         // left: how many of the scores that agree with `cut` so far are kept
        for (int shift = 28; shift >= 0; shift -= 4)
        {
            for (int v = 0; v < Bins; v++) sh[v * SelectGroup + tid] = 0;
            if (choose)
                for (int b = from; b < to; b++)
                {
                    int s = Bits(score[sAt + b]);
                    if (((s ^ cut) >> shift >> 4) == 0) sh[((s >> shift) & 15) * SelectGroup + tid]++;
                }
            Group.Barrier();
            int at = tid / Parts * SelectGroup + tid % Parts, part = 0;                     // 16 bins of 128 counts: thread t adds 16 of bin t / 8
            for (int i = 0; i < SelectGroup; i += Parts) part += sh[at + i];
            Group.Barrier();
            sh[at] = part;
            Group.Barrier();
            int digit = 0, above2 = 0; bool found = false;
            for (int v = Bins - 1; v >= 0; v--)
            {
                int all = 0;
                for (int i = 0; i < Parts; i++) all += sh[v * SelectGroup + i];
                if (!found && above2 + all >= left) { digit = v; found = true; }
                if (!found) above2 += all;
            }
            cut |= digit << shift; left -= above2;
            Group.Barrier();
        }
        int above = 0, equal = 0;
        if (choose)
            for (int b = from; b < to; b++)
            {
                int s = Bits(score[sAt + b]);
                if (s > cut) above++;
                if (s == cut) equal++;
            }
        sh[tid] = above; sh[SelectGroup + tid] = equal;
        Group.Barrier();
        int aboveBefore = 0, equalBefore = 0, aboveAll = 0;
        for (int i = 0; i < SelectGroup; i++)
        {
            int a = sh[i];
            aboveAll += a;
            if (i < tid) { aboveBefore += a; equalBefore += sh[SelectGroup + i]; }
        }
        int ties = budget - aboveAll;
        for (int b = from; b < to; b++)
        {
            if (!choose) { lists[lAt + b] = b; continue; }
            int s = Bits(score[sAt + b]);
            if (s > cut) { lists[lAt + aboveBefore + Math.Min(equalBefore, ties)] = b; aboveBefore++; }
            else if (s == cut)
            {
                if (equalBefore < ties) lists[lAt + aboveBefore + equalBefore] = b;
                equalBefore++;
            }
        }
    }
}
