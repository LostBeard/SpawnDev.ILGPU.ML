using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

// CUDA: the row of a token rounded once, for the kernels of Row16, EvenRow16 and Row16Of6. Every group of those rounded all of the row for itself: 64 multiplications, roundings and packings a thread before its first weight.
// Here the launch that writes the row (a norm, a feed-forward's gate, an attention's merge) writes it rounded as well, with the bits the kernels would have made. A form of its own beside the two of RoundedRows.cs, for dp2a:
// 20 words for 32 values: 16 with two numbers each, the step, the step times the sum, the sums of the first and of the last 16.
public partial class FusedDequantMatMul
{
    /// <summary>
    /// One row times Q4_K, Q5_K and Q6_K on CUDA takes its inputs rounded by the launch that made them. MEASURED 2027-01-01 (RTX 4070, Nsight Systems, us a product, rounded by every group -> once): 4096 -> 2 x 12288 133.7 -> 127.3, 4096 -> 6144 40.7 -> 32.6, 12288 -> 4096 63.8 -> 62.5, 3072 -> 2 x 8192 65.4 -> 64.0,
    /// 2560 -> 2560 16.2 -> 14.5, 1536 -> 2 x 8960 37.0 -> 35.5. A launch of its own takes 1.2 (<see cref="PairsFrom"/>). Env GGUF_ROUND_ONCE=0 is the A/B.
    /// </summary>
    internal static bool RoundOnce = Environment.GetEnvironmentVariable("GGUF_ROUND_ONCE") != "0";
    /// <summary>Rows of this many values or more are rounded by a launch of their own where none before has done it: shorter ones gain about what it takes. Env GGUF_ROUND_ONCE_FROM.</summary>
    internal static int PairsFrom = int.TryParse(Environment.GetEnvironmentVariable("GGUF_ROUND_ONCE_FROM"), out int pairsFrom) ? pairsFrom : 4096;
    /// <summary>Products that found their row rounded, and launches only for that (tests).</summary>
    internal long PairsTaken { get; private set; }
    internal long PairLaunches { get; private set; }

    /// <summary>Products on a second stream read the rows of this one, and never round for themselves: both would write to one place.</summary>
    internal FusedDequantMatMul? PairsFromOther;

    // one buffer for each number of values, as with the other forms: a recorded step goes on writing to it
    private readonly Dictionary<int, (MemoryBuffer1D<int, Stride1D.Dense> Words, long Run, string? Row, (MemoryBuffer, long) Of)> _pairs = new();
    private readonly HashSet<(string Row, int Values)> _rowsInPairs = new();
    private Action<KernelConfig, ArrayView<F4>, ArrayView<int>, int>? _roundPairs;
    private MemoryBuffer1D<int, Stride1D.Dense> PairWords(int values)
    {
        if (_pairs.TryGetValue(values, out var last)) return last.Words; var made = _accelerator.Allocate1D<int>(values / 32 * 20); _pairs[values] = (made, -1, null, default); return made;
    }
    private bool TakesPairs(int values) => RoundOnce && values % 256 == 0 && Row16Way is 4 or 8 && !RowsAlike && !Int8ActGemv && !ForceGenericRows && PackedRows != true;

    /// <summary>For a caller that knows that a product of <paramref name="type"/> takes the row next: what the launch that writes it has to round as well. <paramref name="row"/> may name one content only. Null: that product rounds for itself, or not.</summary>
    internal RoundedRow? RoundsPairs(string row, FV output, int values, GGMLType type)
        => RoundInNorms && type is (GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q6_K) && TakesPairs(values) ? new RoundedRow(this, row, values, false, PlaceOf(output, values), true) : null;

    /// <summary>No row rounded so far is taken any more: for a caller whose names stand for other values from here on (<see cref="Graph.GraphExecutor.ForwardGeneration"/> does it for graphs).</summary>
    internal void ForgetPairs() { foreach (int values in _pairs.Keys.ToArray()) { var (words, _, _, _) = _pairs[values]; _pairs[values] = (words, -1, null, default); } }

    // the row as a kernel reads it; true: rounded
    private bool RowFor(FV input, int K, string? row, out ArrayView<F4> x4)
    {
        x4 = input.SubView(0, (long)K).BaseView.Cast<F4>(); if (!TakesPairs(K)) return false;
        var from = PairsFromOther ?? this; long run = Graph.GraphExecutor.ForwardGeneration; var of = PlaceOf(input, K); if (row != null) from._rowsInPairs.Add((row, K));
        if (!(row != null && from._pairs.TryGetValue(K, out var last) && last.Row == row && last.Run == run && last.Of == of))
        {
            if (K < PairsFrom || PairsFromOther != null) return false; var words = PairWords(K);
            (_roundPairs ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<int>, int>(RoundPairsImpl))(new KernelConfig((K / 32 + 63) / 64, 64), x4, words.View.BaseView, K / 32); _pairs[K] = (words, run, row, of); PairLaunches++;
        }
        else PairsTaken++;
        x4 = from._pairs[K].Words.View.BaseView.Cast<F4>(); return true;
    }

    private static void RoundPairsImpl(ArrayView<F4> x4, ArrayView<int> to, int blocks)
    {
        int block = Grid.IdxX * Group.DimX + Group.IdxX; if (block >= blocks) return; var r = Round32(x4, block * 8); int at = block * 5; var into = to.Cast<W16>().AsAligned16();
        into[at] = new W16 { a = r.A, b = r.B, c = r.C, d = r.D }; into[at + 1] = new W16 { a = r.E, b = r.F, c = r.G, d = r.H }; into[at + 2] = new W16 { a = r.I, b = r.J, c = r.K, d = r.L }; into[at + 3] = new W16 { a = r.M, b = r.N, c = r.O, d = r.P };
        into[at + 4] = new W16 { a = (int)Interop.FloatAsInt(r.Step), b = (int)Interop.FloatAsInt(r.Sum), c = r.SumFirst, d = r.SumSecond };
    }

    /// <summary>As <see cref="RoundPairsImpl"/> writes them.</summary>
    internal struct RoundToPairs : IRoundRow
    {
        public readonly float Most => 32512f;
        public readonly void Put(ArrayView<int> to, int block, int part, int p, int q, int r, int s) { int at = block * 20 + part * 2; to[at] = Pair(p, q); to[at + 1] = Pair(r, s); }
        public readonly void PutStep(ArrayView<int> to, int block, float step, int first, int second) => default(RoundTo16).PutStep(to, block, step, first, second);
    }

    /// <summary>A launch whose threads have four values each, those of a block eight lanes that lie together: rounds the four of place <paramref name="four"/> in the row. For warps of 32.</summary>
    internal static void RoundFour(F4 v, ArrayView<int> to, int four)
    {
        int block = four >> 3, part = four & 7; float most = Largest(v); for (int off = 4; off > 0; off >>= 1) most = MathF.Max(most, Warp.ShuffleXor(most, off));
        float by = most > 1e-30f ? 32512f / most : 0f; int p = Rounded(v.A * by), q = Rounded(v.B * by), r = Rounded(v.C * by), s = Rounded(v.D * by); default(RoundToPairs).Put(to, block, part, p, q, r, s);
        int sum = p + q + r + s - unchecked(4 * RoundBits); sum += Warp.ShuffleXor(sum, 1); sum += Warp.ShuffleXor(sum, 2); int other = Warp.ShuffleXor(sum, 4);
        if (part == 0) default(RoundToPairs).PutStep(to, block, most / 32512f, sum, other);
    }
    /// <summary>The same where a thread has one value, number <paramref name="i"/> of the row, and a warp a block.</summary>
    internal static void RoundOne(float v, ArrayView<int> to, int i)
    {
        int block = i >> 5, lane = i & 31; float most = MathF.Abs(v); for (int off = 16; off > 0; off >>= 1) most = MathF.Max(most, Warp.ShuffleXor(most, off));
        float by = most > 1e-30f ? 32512f / most : 0f; int p = Rounded(v * by), q = Warp.ShuffleXor(p, 1), sum = p - RoundBits; for (int off = 1; off < 16; off <<= 1) sum += Warp.ShuffleXor(sum, off);
        int other = Warp.ShuffleXor(sum, 16); if ((lane & 1) == 0) to[block * 20 + (lane >> 1)] = Pair(p, q); if (lane == 0) default(RoundToPairs).PutStep(to, block, most / 32512f, sum, other);
    }

    private readonly Dictionary<GateKind, Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<int>, int>> _gatePairs = new();
    /// <summary>output = act(gate) * up, one row, and rounded. False: not here.</summary>
    internal bool TryGateRounded(FV gate, FV up, FV output, int n, GateKind kind, RoundedRow? also)
    {
        if (also is not { Pairs: true } to || (((IContiguousArrayView)gate.BaseView).IndexInBytes & 15) != 0 || (((IContiguousArrayView)up.BaseView).IndexInBytes & 15) != 0 || (((IContiguousArrayView)output.BaseView).IndexInBytes & 15) != 0) return false;
        if (!_gatePairs.TryGetValue(kind, out var kernel))
            _gatePairs[kind] = kernel = _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<int>, int>(kind switch { GateKind.Silu => GatePairsImpl<Gates.Silu>, GateKind.GeluTanh => GatePairsImpl<Gates.GeluTanh>, _ => GatePairsImpl<Gates.Gelu> });
        kernel(new KernelConfig((n / 4 + 255) / 256, 256), gate.SubView(0, n).BaseView.Cast<F4>(), up.SubView(0, n).BaseView.Cast<F4>(), output.SubView(0, n).BaseView.Cast<F4>(), to.To, n / 4);
        to.Done(); return true;
    }
    private static void GatePairsImpl<TG>(ArrayView<F4> gate, ArrayView<F4> up, ArrayView<F4> output, ArrayView<int> to, int fours) where TG : struct, IGate
    {
        int four = Grid.IdxX * Group.DimX + Group.IdxX; if (four >= fours) return;      // a row ends with a whole warp: its length is a multiple of 256
        var x = gate.AsAligned16()[four]; var u = up.AsAligned16()[four]; var y = new F4 { A = default(TG).Of(x.A, u.A), B = default(TG).Of(x.B, u.B), C = default(TG).Of(x.C, u.C), D = default(TG).Of(x.D, u.D) }; output.AsAligned16()[four] = y; RoundFour(y, to, four);
    }

    // where the one-row kernels have their rounded inputs from: a type, so that each way has kernels of its own
    private interface IRowFrom
    {
        /// <summary>The 64 values of a unit, in two blocks of 32.</summary>
        static abstract void Unit(ArrayView<F4> x4, int unit, out Inputs16 l, out Inputs16 h);
        /// <summary>16 values of block <paramref name="block"/>, the first (<paramref name="l"/> = 0) or the last (16).</summary>
        static abstract Inputs6 Sixteen(ArrayView<F4> x4, int block, int l);
    }
    private struct RoundsItself : IRowFrom
    {
        public static void Unit(ArrayView<F4> x4, int unit, out Inputs16 l, out Inputs16 h) => Round64(x4, unit * 16, out l, out h);
        public static Inputs6 Sixteen(ArrayView<F4> x4, int block, int l) => Round16(x4, block * 8 + (l >> 2), block * 8 + 4 - (l >> 2));
    }
    private struct IsRounded : IRowFrom
    {
        public static void Unit(ArrayView<F4> x4, int unit, out Inputs16 l, out Inputs16 h) { l = Ready(x4, unit * 10); h = Ready(x4, unit * 10 + 5); }
        private static Inputs16 Ready(ArrayView<F4> x4, int at)
        {
            var from = x4.Cast<W16>().AsAligned16(); W16 a = from[at], b = from[at + 1], c = from[at + 2], d = from[at + 3], e = from[at + 4];
            return new Inputs16 { A = a.a, B = a.b, C = a.c, D = a.d, E = b.a, F = b.b, G = b.c, H = b.d, I = c.a, J = c.b, K = c.c, L = c.d, M = d.a, N = d.b, O = d.c, P = d.d, Step = Interop.IntAsFloat((uint)e.a), Sum = Interop.IntAsFloat((uint)e.b) };
        }
        public static Inputs6 Sixteen(ArrayView<F4> x4, int block, int l)
        {
            var from = x4.Cast<W16>().AsAligned16(); int at = block * 5; W16 a = from[at + (l >> 3)], b = from[at + (l >> 3) + 1], e = from[at + 4];
            return new Inputs6 { A = a.a, B = a.b, C = a.c, D = a.d, E = b.a, F = b.b, G = b.c, H = b.d, Step = Interop.IntAsFloat((uint)e.a), Sum = 32 * (l == 0 ? e.c : e.d) };
        }
    }
}
