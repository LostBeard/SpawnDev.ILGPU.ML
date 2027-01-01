using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

// A product on tensor cores is a grid of tiles, and a tile a loop over K. With a group a tile the last round is rarely full: on 46 cores that work on two groups each, 94 tiles of a Q4_0 matrix 1,536 wide take 171 us and 92 take 111
// (RTX 4070, tools/llm-bench/prompt_tiles_bench.cs columns). So the steps of all tiles across are laid in a row and cut into equal parts, and every tile down has a group for each part, as many in all as groups run at the same time; the sums of a tile that several groups had a part of are added up by a launch
// of its own. The groups of one part read the same weights at the same time, so memory is read once: with cuts that lay differently in every tile down, Mistral 7B's 14336 -> 4096 (33 MB of weights) took 318 us for 40 rows, 242 whole. Such a tile adds up in another order (fp32), nothing else changes.
public partial class FusedDequantMatMul
{
    /// <summary>Tests and A/B (env GGUF_PRODUCT_GROUPS): this many parts of the columns and K, a group for each tile down, on the packed and 16-bit kernels, whatever <see cref="SharedGroups"/> finds best.</summary>
    internal static int? ProductGroups = int.TryParse(Environment.GetEnvironmentVariable("GGUF_PRODUCT_GROUPS"), out int productGroups) ? productGroups : null;

    /// <summary>What a kernel's groups take: <paramref name="Most"/> of them fit on a core; a step (one of a tile over K) takes <paramref name="Alone"/> us for one group on its core and <paramref name="Each"/> times their number for several;
    /// adding up takes <paramref name="Whole"/> us when every tile is cut into equal parts of its own and <paramref name="Across"/> (and <paramref name="AcrossMore"/> for each group on a core) when the cuts lie anywhere.</summary>
    internal readonly record struct GroupCosts(int Most, double Alone, double Each, double Whole, double Across, double AcrossMore);

    // MEASURED (RTX 4070, 12-30, _scratch/groups_bench.cs: 17 products over 1 to 184 groups). 8 us of every launch are taken off the sums
    internal static readonly GroupCosts Tiles128 = new(2, 1.42, 0.985, 9, 8, 9), Tiles32 = new(4, 0.77, 0.47, 6, 7, 0), Tiles128Of16Bits = new(1, 2.0, 2.0, 23, 23, 0), Tiles128OfRows16 = new(1, 1.7, 1.7, 23, 23, 0), Tiles128OfRows16Half = new(1, 1.45, 1.45, 23, 23, 0), Tiles128OfRows8 = new(1, 1.05, 1.05, 23, 23, 0), Tiles64OfRows8 = new(2, 0.75, 0.55, 12, 12, 0), Tiles32OfRows8 = new(3, 0.5, 0.3, 12, 12, 0), Tiles32Of6 = new(1, 0.5, 0.5, 12, 12, 0), Tiles16OfRows8 = new(1, 0.4, 0.2, 12, 12, 0), Tiles128OfQ6Rows = new(1, 1.05, 1.05, 17, 17, 0), Tiles128OfQ6RowsHalf = new(1, 0.8, 0.8, 17, 17, 0), Tiles32Of16Bits = new(4, 0.75, 0.63, 7, 7, 0);

    /// <summary>
    /// How many groups share the <paramref name="down"/> x <paramref name="across"/> tiles of a product, <paramref name="steps"/> steps of K each: as many as tiles (a tile each), a few times as many (each a part of one tile; only when all run at once, as every group takes time to start), or one, two ... for every core, wherever that cuts the tiles.
    /// <paramref name="inStep"/>: every tile is cut into equal parts at the same places, also when that takes several rounds (<see cref="InStep"/>).
    /// </summary>
    internal static int SharedGroups(int down, int across, int steps, int cores, GroupCosts costs, bool inStep = false)
    {
        int tiles = down * across; long all = (long)across * steps; if (ProductGroups is { } wanted) return down * (int)Math.Clamp(wanted, 1, all);
        if (costs.Most > 2 && tiles > 2 * cores) return tiles;      // two on a core keep it busy, and small tiles beyond that fill the gaps: 384 tiles 181 us whole, 205 shared; 160 tiles 131 and 140
        double Of(long groups)
        {
            long rounds = groups / (costs.Most * cores), rest = groups % (costs.Most * cores), on = (rest + cores - 1) / cores;
            return (all * down + groups - 1) / groups * (rounds * costs.Most * costs.Each + (on == 1 ? costs.Alone : on * costs.Each));
        }
        int best = tiles; double least = Of(tiles) * 0.95;      // near a tie: one launch
        if (inStep)
        {
            for (int parts = 2; parts <= Math.Min(8, steps / 2); parts++) { double us = Of((long)tiles * parts) + costs.Whole; if (us < least) (best, least) = (tiles * parts, us); }
            return best;
        }
        for (int parts = 2; parts <= Math.Min(8, steps / 2) && tiles * parts <= costs.Most * cores; parts++) { double us = Of((long)tiles * parts) + costs.Whole; if (us < least) (best, least) = (tiles * parts, us); }
        for (int on = 1; on <= costs.Most; on++) { int groups = on * cores / down * down; if (groups == 0) continue; if (all * down < 2L * groups) break; double us = Of(groups) + costs.Across + costs.AcrossMore * on; if (us < least) (best, least) = (groups, us); }
        return best;
    }

    /// <summary>
    /// Whether the groups of a product must go through the input's rows in step: when these (16 bits a value) do not fit into the card's L2 cache. Every column of tiles reads all of them, and only groups that are at the same place of K at the same time share a read.
    /// MEASURED (RTX 2060 12 GB, 3 MB of L2; Lore, 12-30, Gemma 3 4B, 256 rows, ms a prompt): Q6_K 10240 -> 2560, 5 MB of rows, in step 18.9 (200 groups), nearly as many groups cut anywhere 23.0 (194), one or two for each core cut anywhere 21.2 (68); Q4_K 13.0, 19.0, 14.0;
    /// with 2,048 values (1 MB) the last way is the fastest, 7.0 against 8.7 and 9.5. An RTX 4070 (36 MB) does not mind.
    /// </summary>
    private bool InStep(int M, int K) => CudaCaps.SmallCache(_accelerator) && (long)M * K * 2 > SmallCacheRows;
    private const long SmallCacheRows = 2L << 20;      // between the two that were measured, 1 and 5 MB

    // where the groups leave the sums of the tiles they had a part of: two places a group (the generators say which)
    private FV PartsOf(bool shared, int groups, int high) { long most = shared ? 2L * groups * high * 128 : 256; return GrowScratch(ref _s8Part, most).View.SubView(0, most).Cast<uint, float>(); }

    private readonly Dictionary<GateKind, Action<KernelConfig, FV, FV, FV, int, int, int, int, int, int>> _joinParts = new();
    private Action<KernelConfig, FV, FV, FV, int, int, int, int, int, int> LoadJoin<TG>() where TG : unmanaged, IGate => _accelerator.LoadStreamKernel<FV, FV, FV, int, int, int, int, int, int>(JoinPartsImpl<TG>);

    /// <summary><paramref name="scale"/>: what each row is multiplied with, no elements: nothing. <paramref name="turn"/>: gate and up columns stand in turns of that many in a tile.</summary>
    private void JoinParts(FV parts, FV scale, FV output, int M, int N, int steps, int tiles, int groups, int high, int turn, GateKind gate)
    {
        if (!_joinParts.TryGetValue(gate, out var join)) _joinParts[gate] = join = gate switch { GateKind.Silu => LoadJoin<Gates.Silu>(), GateKind.GeluTanh => LoadJoin<Gates.GeluTanh>(), GateKind.Gelu => LoadJoin<Gates.Gelu>(), _ => LoadJoin<Gates.None>() };
        join(new KernelConfig(tiles * (high * (gate == GateKind.None ? 128 : 64) / JoinedAtOnce), 256), parts, scale, output, M, N, steps, groups, high, turn);
    }

    private const int JoinedAtOnce = 1024;      // numbers a group of the join writes, so that a few tiles keep all cores busy too

    // several groups a tile; tiles that one group of the product did whole are written already. The others: the sums of the groups that had a part of it, in the order of K
    private static void JoinPartsImpl<TG>(FV parts, FV scale, FV o, int M, int N, int steps, int groups, int high, int turn) where TG : unmanaged, IGate
    {
        int down = (M + high - 1) / high, wide = default(TG).Gated ? 64 : 128, slices = high * wide / JoinedAtOnce, tile = Grid.IdxX / slices, slice = Grid.IdxX - tile * slices, tileRow = tile % down, tileCol = tile / down; int shares = groups / down; long all = (long)((N + wide - 1) / wide) * steps, at = (long)tileCol * steps;
        int first = (int)(((at + 1) * shares - 1) / all), last = (int)(((at + steps) * shares - 1) / all); if (first == last) return;
        long size = high * 128;
        for (int i = slice * JoinedAtOnce + Group.IdxX; i < (slice + 1) * JoinedAtOnce; i += Group.Dimension.X)
        {
            int r = i / wide, c = i - r * wide, m = tileRow * high + r, n = tileCol * wide + c; if (m >= M || n >= N) continue;
            int from = r * 128 + (default(TG).Gated ? c / turn * 2 * turn + c % turn : c); float sum = 0f, up = 0f;
            for (int g = first; g <= last; g++)
            {
                long part = (2L * (g * down + tileRow) + (g == first ? 1 : 0)) * size + from;      // only the first began before this tile (or with it): its second place
                 sum += parts[part]; if (default(TG).Gated) up += parts[part + turn];
            }
            float s = scale.Length > 0 ? scale[m] : 1f; o[(long)m * N + n] = default(TG).Gated ? default(TG).Of(sum * s, up * s) : sum * s;
        }
    }
}
