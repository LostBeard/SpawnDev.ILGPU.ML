using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

// The inputs of packed products (PackedInput, TokenInputs) rounded by the norm that makes them. A block's norm holds the row in its registers already, so the launch that only read it again to round it goes: Gemma 4 E4B had 82 of those a token,
// E2B 68, about 7 us each in Chrome on an RTX 2060. The bits are those of that launch: the same steps over the same values, which pass through the group's memory first, so that no compiler joins the norm's factors with those of the rounding.
public partial class FusedDequantMatMul
{
    /// <summary>Norms round the rows that packed products take (true, the default) or leave it to a launch of its own. Env GGUF_ROUND_IN_NORMS = 0.</summary>
    public static bool RoundInNorms = Environment.GetEnvironmentVariable("GGUF_ROUND_IN_NORMS") != "0";

    // the rows that products of an earlier run took rounded, by name and number of values: true in 8 bits, false in 16
    private readonly Dictionary<(string Row, int Values), bool> _rowsRounded = new();

    /// <summary>How often a norm rounded a row in place of a launch (tests).</summary>
    internal long RowsRoundedByNorms { get; private set; }

    /// <summary>A row that a norm is about to write and a packed product takes rounded: where the rounded values go. <see cref="Done"/> once the launch that writes both is issued.</summary>
    internal readonly struct RoundedRow(FusedDequantMatMul products, string row, int values, bool eight, (MemoryBuffer, long) of, bool pairs = false)
    {
        internal bool Eight => eight;
        /// <summary>The form of the one-row kernels of CUDA (<see cref="RoundToPairs"/>).</summary>
        internal bool Pairs => pairs;
        internal ArrayView<int> To => (pairs ? products.PairWords(values) : products.RoundedBytes(values, eight)).View.BaseView;
        internal void Done()
        {
            if (pairs) { products._pairs[values] = (products.PairWords(values), Graph.GraphExecutor.ForwardGeneration, row, of); products.RowsRoundedByNorms++; return; }
            var all = eight ? products._packedInputs8 : products._packedInputs;
            all[values] = (products.RoundedBytes(values, eight), Graph.GraphExecutor.ForwardGeneration, row, of); products.RowsRoundedByNorms++;
        }
    }

    /// <summary>What a norm that writes <paramref name="output"/> under the name <paramref name="row"/> has to round as well: null unless a packed product took this row rounded in an earlier run.</summary>
    internal RoundedRow? RoundsToo(string? row, FV output, int values)
    {
        if (RoundInNorms && !string.IsNullOrEmpty(row) && _rowsInPairs.Contains((row, values))) return TakesPairs(values) ? new RoundedRow(this, row, values, false, PlaceOf(output, values), true) : null;
        if (!RoundInNorms || string.IsNullOrEmpty(row) || !_rowsRounded.TryGetValue((row, values), out bool eight)) return null;
        return new RoundedRow(this, row, values, eight, PlaceOf(output, values));
    }

    private static (MemoryBuffer, long) PlaceOf(FV input, int values) { var x = input.SubView(0, (long)values).BaseView; return (((IArrayView)x).Buffer, ((IContiguousArrayView)x).IndexInBytes); }

    // One buffer for each number of values and each number of bits: a recorded step goes on writing to it, so none is ever replaced. 20 words for 32 inputs in 16 bits, for 64 in 8.
    private MemoryBuffer1D<int, Stride1D.Dense> RoundedBytes(int values, bool eight)
    {
        var all = eight ? _packedInputs8 : _packedInputs; if (all.TryGetValue(values, out var last)) return last.Bytes;
        var made = _accelerator.Allocate1D<int>(values / (eight ? 64 : 32) * 20); all[values] = (made, -1, null, default); return made;
    }

    /// <summary>How the rounded values of a row lie: a type, so that each form has a kernel of its own. A block is 32 values, four of each of eight threads.</summary>
    internal interface IRoundRow
    {
        /// <summary>The whole number that the largest value of a block becomes.</summary>
        float Most { get; }
        /// <summary>The four values of thread <paramref name="part"/> (0 to 7) of a block.</summary>
        void Put(ArrayView<int> to, int block, int part, int p, int q, int r, int s);
        /// <summary>The step of a block, and the sums of its whole numbers: the first 16 and the last 16.</summary>
        void PutStep(ArrayView<int> to, int block, float step, int first, int second);
    }

    /// <summary>As <see cref="PackInputImpl"/>: 20 words for a block.</summary>
    internal struct RoundTo16 : IRoundRow
    {
        public readonly float Most => 32512f;
        public readonly void Put(ArrayView<int> to, int block, int part, int p, int q, int r, int s) { int at = block * 20 + part; to[at] = (int)LowBytes(p, q, r, s); to[at + 8] = (int)HighBytes(p, q, r, s); }
        public readonly void PutStep(ArrayView<int> to, int block, float step, int first, int second)
        { int at = block * 20 + 16; to[at] = (int)Interop.FloatAsInt(step); to[at + 1] = (int)Interop.FloatAsInt(step * (first + second)); to[at + 2] = first; to[at + 3] = second; }
    }

    /// <summary>As <see cref="PackInput8Impl"/>: 20 words for two blocks.</summary>
    internal struct RoundTo8 : IRoundRow
    {
        public readonly float Most => 127f;
        public readonly void Put(ArrayView<int> to, int block, int part, int p, int q, int r, int s) => to[(block >> 1) * 20 + (block & 1) * 8 + part] = (int)LowBytes(p, q, r, s);
        public readonly void PutStep(ArrayView<int> to, int block, float step, int first, int second)
        { int at = (block >> 1) * 20 + 16 + (block & 1) * 2; to[at] = (int)Interop.FloatAsInt(step); to[at + 1] = (int)Interop.FloatAsInt(step * (first + second)); }
    }

    /// <summary>
    /// The end of a norm that rounds: every thread its own four values, the eight threads of a block together. One thread for a whole block, as in the launch of its own, held 32 values at once: too many registers for a group of 1,024 threads on CUDA,
    /// and 2 to 3 us on an RTX 2060. <paramref name="s"/>: the group's memory, four floats a thread, still read when this begins.
    /// </summary>
    internal static void RoundRow<TR>(F4 v, ArrayView<float> s, ArrayView<int> to, int row, int C) where TR : unmanaged, IRoundRow
    {
        int tid = Group.IdxX, lead = tid & ~7, part = tid & 7, block = row * (C >> 5) + (tid >> 3), at = tid * 4; var form = default(TR);
        Group.Barrier(); s[at] = v.A; s[at + 1] = v.B; s[at + 2] = v.C; s[at + 3] = v.D; Group.Barrier();
        float a = s[at], b = s[at + 1], c = s[at + 2], d = s[at + 3], most = 0f;
        for (int i = 0; i < 8; i++) { int o = (lead + i) * 4; most = MathF.Max(most, MathF.Max(MathF.Max(MathF.Abs(s[o]), MathF.Abs(s[o + 1])), MathF.Max(MathF.Abs(s[o + 2]), MathF.Abs(s[o + 3])))); }
        float by = most > 1e-30f ? form.Most / most : 0f; int p = Rounded(a * by), q = Rounded(b * by), r = Rounded(c * by), t = Rounded(d * by);
        form.Put(to, block, part, p, q, r, t);
        Group.Barrier(); s[tid] = p + q + r + t - unchecked(4 * RoundBits); Group.Barrier();       // a whole number below 2^18: exact
        if (part == 0) form.PutStep(to, block, most / form.Most, (int)(s[tid] + s[tid + 1] + s[tid + 2] + s[tid + 3]), (int)(s[tid + 4] + s[tid + 5] + s[tid + 6] + s[tid + 7]));
    }
}
