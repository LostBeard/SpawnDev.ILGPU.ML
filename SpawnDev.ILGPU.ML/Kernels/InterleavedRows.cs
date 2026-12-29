using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Q8_0, Q4_0, Q5_0, Q4_K, Q5_K, Q6_K, F16 and BF16 matrices for the processor (Velocity): eight rows interleaved in the buffer the matrix is in, so that a warp's load is one vector and a row is a lane. The unit is two blocks of eight rows: 8 words of fp16 scales
/// (a row's word: the first block's in the low half, the second's in the high one), the words of the first block (one of each row, then the next of each), those of the second (the K types: InterleavedRows.KTypes.cs). As many bytes as in the file.
/// The layout is the idea of pull request 6 by Joshua Bredwell and Kira Bredwell (llama.cpp's repacked matrices), with fp32 inputs.
/// </summary>
public sealed partial class InterleavedRows : IDisposable
{
    internal const int Rows = 8, Block = 32, Quads = Block / 4;
    // How the kernels are written, for .NET's compiler (12-28, 14% faster together): positions of inputs are 64-bit numbers, so that "+ 3" becomes part of the load (with an int it is computed and widened first), and the weight is the first factor,
    // so that the load can be part of the multiply-add.
    private readonly Accelerator _accelerator;
    private Action<Index1D, ArrayView1D<short, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, int>? _order;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _q8, _q4, _q8Four, _q4Four;

    /// <summary>For matrices on <paramref name="accelerator"/>.</summary>
    public InterleavedRows(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>Whether a matrix can be kept in this layout: on the processor, outputs in eights, inputs in 64s (a K type: in 256s, its block).</summary>
    public static bool Fits(Accelerator accelerator, GGMLType type, long outputs, long inputs) =>
        accelerator.AcceleratorType == AcceleratorType.Velocity && (type is GGMLType.Q8_0 or GGMLType.Q4_0 or GGMLType.Q5_0 || HalvesOfK(type) > 0) && outputs >= Rows && outputs % Rows == 0 && inputs >= 2 * Block && inputs % Math.Max(ValuesOf(type), 2 * Block) == 0;

    // The types whose blocks stay whole, in words side by side: 16-bit halves of a block and its values (a K type's 256; of plain 16-bit numbers any 64). 0 halves: another type.
    private static int HalvesOfK(GGMLType type) => type switch { GGMLType.Q4_K => 72, GGMLType.Q5_K => 88, GGMLType.Q6_K => 105, GGMLType.F16 or GGMLType.BF16 => 64, _ => 0 };
    private static int ValuesOf(GGMLType type) => type is GGMLType.F16 or GGMLType.BF16 ? 64 : HalvesOfK(type) > 0 ? 256 : Block;
    private static long BytesOf(GGMLType type, long outputs, int inputs) => HalvesOfK(type) is > 0 and var halves ? outputs * (inputs / ValuesOf(type)) * 2 * halves : outputs * (inputs / Block) * (2 + 4 * WordsPerBlock(type));

    /// <summary>Whether the loaders keep a model's matrices in this layout (default; the environment variable GGUF_PROCESSOR_ROWS=0 turns it off). Read when a model is loaded.</summary>
    public static bool Enabled { get; set; } = Environment.GetEnvironmentVariable("GGUF_PROCESSOR_ROWS") != "0";

    // What the registry has as the type of a matrix in this layout. No file has these numbers, and whoever reads the bytes and does not know them says so instead of computing with them.
    private const int KeptFrom = 10000;

    /// <summary>The registry's type for a matrix of <paramref name="type"/> in this layout.</summary>
    internal static GGMLType Kept(GGMLType type) => type is GGMLType.Q8_0 or GGMLType.Q4_0 or GGMLType.Q5_0 || HalvesOfK(type) > 0 ? (GGMLType)(KeptFrom + (int)type) : throw new NotSupportedException($"{type}");

    /// <summary>The file's type of a matrix the registry has in this layout; null: it is not in it.</summary>
    internal static GGMLType? InFile(GGMLType type) => (int)type >= KeptFrom ? (GGMLType)((int)type - KeptFrom) : null;

    /// <summary>
    /// The matrices of a model that can be kept in this layout, with their sizes: those of the right sizes that nothing but products and lookups of whole rows read. A table that is also the output matrix is one tensor of the file under
    /// two names (<paramref name="bytesOf"/>): it is in this layout for both or for none.
    /// </summary>
    internal static Dictionary<string, (int Outputs, int Inputs)> Of(Accelerator accelerator, ModelGraph graph, IEnumerable<string> quantized, Func<string, GGMLType> typeOf, Func<string, object> bytesOf)
    {
        var fit = new Dictionary<string, (int Outputs, int Inputs)>(); if (!Enabled || accelerator.AcceleratorType != AcceleratorType.Velocity) return fit;
        var names = quantized.Where(graph.Initializers.ContainsKey).ToHashSet(); var given = graph.Outputs.Select(o => o.Name).ToHashSet(); var not = new HashSet<string>(names.Where(given.Contains));
        foreach (var node in graph.Nodes)
            for (int i = 0; i < node.Inputs.Count; i++)
            {
                string name = node.Inputs[i]; if (!names.Contains(name)) continue;
                bool product = node.OpType == "MatMul" && i == 1, lookup = node.OpType == "Gather" && i == 0 && (node.Attributes == null || !node.Attributes.TryGetValue("axis", out var axis) || axis.GetInt64() == 0);
                if (!(product || lookup) || graph.Initializers[name] is not { Length: 2 } shape) { not.Add(name); continue; }
                var size = product ? (shape[1], shape[0]) : (shape[0], shape[1]);        // a product's matrix is declared [inputs, outputs], a table [rows, width]
                if (!Fits(accelerator, typeOf(name), size.Item1, size.Item2) || fit.TryGetValue(name, out var other) && other != size) not.Add(name); else fit[name] = size;
            }
        foreach (var one in names.GroupBy(bytesOf)) if (one.Any(n => not.Contains(n) || !fit.ContainsKey(n)) || one.Select(n => fit[n]).Distinct().Count() > 1) foreach (string n in one) fit.Remove(n);
        return fit;
    }

    private static int WordsPerBlock(GGMLType type) => type switch { GGMLType.Q4_0 => Quads / 2, GGMLType.Q5_0 => 1 + Quads / 2, _ => Quads };

    /// <summary>Puts a matrix as the file has it into this layout, in its own buffer. Needs a scratch of at most <paramref name="scratchBytes"/> (one group of rows at least), which is free again when the method returns.</summary>
    public void Interleave(ArrayView1D<byte, Stride1D.Dense> weights, int outputs, int inputs, GGMLType type, long scratchBytes = 64L << 20)
    {
        if (!Fits(_accelerator, type, outputs, inputs)) throw new NotSupportedException($"{type} {outputs} x {inputs} on {_accelerator.AcceleratorType}");
        int halves = HalvesOfK(type), words = WordsPerBlock(type), blocks = inputs / ValuesOf(type); long group = BytesOf(type, Rows, inputs), groups = outputs / Rows, most = Math.Clamp(scratchBytes / group, 1, groups);
        if (weights.Length < group * groups) throw new ArgumentException($"{weights.Length} bytes for {outputs} x {inputs} in {type}");
        if (halves > 0) _orderK ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<short, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, int>(OrderKImpl);
        else _order ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<short, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, int>(OrderImpl);
        using var scratch = _accelerator.Allocate1D<byte>(group * most);
        for (long g = 0; g < groups; g += most)
        {
            long bytes = Math.Min(most, groups - g) * group; var part = weights.SubView(g * group, bytes); var from = scratch.View.SubView(0, bytes);
            from.CopyFrom(part);
            (halves > 0 ? _orderK! : _order!)(checked((int)(bytes / 4)), from.Cast<byte, short>(), part.Cast<byte, int>(), blocks, halves > 0 ? halves : words);
        }
        _accelerator.Synchronize();
    }

    // Word i of the new order from the halves of the old one.
    private static void OrderImpl(Index1D i, ArrayView1D<short, Stride1D.Dense> file, ArrayView1D<int, Stride1D.Dense> w, int blocks, int words)
    {
        int pair = Rows + 2 * words * Rows, unit = i / pair, t = i % pair, pairs = blocks / 2, group = unit / pairs, p = unit % pairs, size = 1 + 2 * words;      // a block's halves
        int row = t % Rows, start = ((group * Rows + row) * blocks + 2 * p) * size, low, high;
        if (t < Rows) { low = start; high = start + size; }
        else
        {
            int u = (t - Rows) / Rows, second = u / words;
            low = start + second * size + 1 + 2 * (u - second * words); high = low + 1;
        }
        w[i] = (file[low] & 0xffff) | (file[high] << 16);
    }

    /// <summary>output[m, n] = the sum over k of input[m, k] * weights[n, k], for a matrix in this layout.</summary>
    public void Forward(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weights, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, GGMLType type)
    {
        if (!Fits(_accelerator, type, N, K)) throw new NotSupportedException($"{type} {N} x {K} on {_accelerator.AcceleratorType}");
        var w = weights.SubView(0, BytesOf(type, N, K)).Cast<byte, int>(); if (type is GGMLType.Q4_K or GGMLType.Q5_K) { ForwardWithSums(input, w, output, M, K, N, type); return; }
        int fours = M / 4, rest = M - 4 * fours, groups = N / Rows;
        if (fours > 0) (type switch { GGMLType.Q4_0 => _q4Four ??= Load(Q4FourImpl), GGMLType.Q5_0 => _q5Four ??= Load(Q5FourImpl), GGMLType.Q6_K => _q6KFour ??= Load(Q6KFourImpl), GGMLType.F16 => _f16Four ??= Load(SixteenFourImpl<OfF16>), GGMLType.BF16 => _bf16Four ??= Load(SixteenFourImpl<OfBF16>), _ => _q8Four ??= Load(Q8FourImpl) })(new KernelConfig(checked(fours * groups), Rows), input, w, output, K, N);
        if (rest > 0) (type switch { GGMLType.Q4_0 => _q4 ??= Load(Q4Impl), GGMLType.Q5_0 => _q5 ??= Load(Q5OneImpl), GGMLType.Q6_K => _q6K ??= Load(Q6KOneImpl), GGMLType.F16 => _f16 ??= Load(SixteenOneImpl<OfF16>), GGMLType.BF16 => _bf16 ??= Load(SixteenOneImpl<OfBF16>), _ => _q8 ??= Load(Q8Impl) })(new KernelConfig(checked(rest * groups), Rows), input.SubView(4L * fours * K, (long)rest * K), w, output.SubView(4L * fours * N, (long)rest * N), K, N);
    }

    /// <summary>output[i, :] = row indices[i] of a matrix in this layout: a table of words that is the output matrix too. As <see cref="FusedDequantGather.GatherAxis0"/>: a negative index counts from the end, one outside gives zeros.</summary>
    public void Gather(ArrayView1D<byte, Stride1D.Dense> table, ArrayView1D<float, Stride1D.Dense> indices, ArrayView1D<float, Stride1D.Dense> output, int count, int width, int rows, GGMLType type)
    {
        if (!Fits(_accelerator, type, rows, width)) throw new NotSupportedException($"{type} {rows} x {width} on {_accelerator.AcceleratorType}");
        if (type is not (GGMLType.Q8_0 or GGMLType.Q4_0))
        {
            _gatherK ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(GatherKImpl);
            _gatherK(checked(count * width), table.SubView(0, BytesOf(type, rows, width)).Cast<byte, int>(), indices, output, width, rows, (int)type); return;
        }
        _gather ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(GatherImpl);
        _gather(checked(count * width), table.SubView(0, BytesOf(type, rows, width)).Cast<byte, int>(), indices, output, width, rows, WordsPerBlock(type));
    }
    private Action<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _gather;

    private static void GatherImpl(Index1D i, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> indices, ArrayView1D<float, Stride1D.Dense> output, int width, int rows, int words)
    {
        int at = i / width, column = i - at * width, n = (int)indices[at]; if (n < 0) n += rows;
        if (n < 0 || n >= rows) { output[i] = 0f; return; }
        int pair = Rows + 2 * words * Rows, pairs = width / (2 * Block), start = (n / Rows * pairs + column / (2 * Block)) * pair, row = n % Rows, h = column / Block % 2, v = column % Block, first = start + Rows + h * words * Rows, value;
        if (words == Quads) value = (w[first + v / 4 * Rows + row] << (24 - v % 4 * 8)) >> 24;
        else { int low = v % 16; value = ((w[first + low / 4 * Rows + row] >> (low % 4 * 8 + (v < 16 ? 0 : 4))) & 15) - 8; }
        output[i] = value * Scale(w[start + row] >> (16 * h));
    }

    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int> Load(Action<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int> kernel) => _accelerator.LoadStreamKernel(kernel);

    // fp16 -> fp32 in whole-number steps: right for zeros and for the smallest numbers too (a scale is never infinite).
    internal static float Scale(int half)
    {
        float size = Interop.IntAsFloat((uint)(half & 0x7fff) << 13) * 5.192296858534828E+33f;      // 2^112
        return (half & 0x8000) != 0 ? -size : size;
    }

    // A group for eight outputs of one input row: Velocity knows then that all its lanes read the same inputs, and loads one for all. With the input row computed from a thread's own index it asked at every load whether the lanes
    // agree (found by Data, 2026-12-28).
    // A sum for each byte of a word: one sum would wait for its own last addition.
    private static void Q8Impl(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int K, int N)
    {
        const int Pair = Rows + 2 * Quads * Rows;
        int groups = N / Rows, m = Grid.IdxX / groups, group = Grid.IdxX - m * groups, row = Group.IdxX, pairs = K / (2 * Block), line = m * K;
        float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
        for (int p = 0; p < pairs; p++)
        {
            int at = (group * pairs + p) * Pair, both = w[at + row];
            for (int h = 0; h < 2; h++)
            {
                int first = at + Rows + h * Quads * Rows, from = line + (2 * p + h) * Block;
                float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f;
                for (int j = 0; j < Quads; j++)
                {
                    int q = w[first + j * Rows + row]; long k = from + j * 4;
                    a0 = float.MultiplyAddEstimate((q << 24) >> 24, x[k], a0);
                    a1 = float.MultiplyAddEstimate((q << 16) >> 24, x[k + 1], a1);
                    a2 = float.MultiplyAddEstimate((q << 8) >> 24, x[k + 2], a2);
                    a3 = float.MultiplyAddEstimate(q >> 24, x[k + 3], a3);
                }
                float d = Scale(both >> (16 * h));
                s0 = float.MultiplyAddEstimate(d, a0, s0); s1 = float.MultiplyAddEstimate(d, a1, s1);
                s2 = float.MultiplyAddEstimate(d, a2, s2); s3 = float.MultiplyAddEstimate(d, a3, s3);
            }
        }
        output[Grid.IdxX * Rows + row] = (s0 + s1) + (s2 + s3);
    }

    // A word holds values 4 j .. + 3 of its block in the low halves of its bytes and those 16 further in the high ones, each 8 too large: with the top bit of every half turned over they are signed numbers of four bits.
    private static void Q4Impl(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int K, int N)
    {
        const int Pair = Rows + Quads * Rows;
        int groups = N / Rows, m = Grid.IdxX / groups, group = Grid.IdxX - m * groups, row = Group.IdxX, pairs = K / (2 * Block), line = m * K;
        float s = 0f;
        for (int p = 0; p < pairs; p++)
        {
            int at = (group * pairs + p) * Pair, both = w[at + row];
            for (int h = 0; h < 2; h++)
            {
                int first = at + Rows + h * (Quads / 2) * Rows, from = line + (2 * p + h) * Block;
                float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f, h0 = 0f, h1 = 0f, h2 = 0f, h3 = 0f;
                for (int j = 0; j < Quads / 2; j++)
                {
                    int q = w[first + j * Rows + row] ^ unchecked((int)0x88888888); long k = from + j * 4;
                    a0 = float.MultiplyAddEstimate((q << 28) >> 28, x[k], a0); h0 = float.MultiplyAddEstimate((q << 24) >> 28, x[k + 16], h0);
                    a1 = float.MultiplyAddEstimate((q << 20) >> 28, x[k + 1], a1); h1 = float.MultiplyAddEstimate((q << 16) >> 28, x[k + 17], h1);
                    a2 = float.MultiplyAddEstimate((q << 12) >> 28, x[k + 2], a2); h2 = float.MultiplyAddEstimate((q << 8) >> 28, x[k + 18], h2);
                    a3 = float.MultiplyAddEstimate((q << 4) >> 28, x[k + 3], a3); h3 = float.MultiplyAddEstimate(q >> 28, x[k + 19], h3);
                }
                s = float.MultiplyAddEstimate(Scale(both >> (16 * h)), ((a0 + a1) + (a2 + a3)) + ((h0 + h1) + (h2 + h3)), s);
            }
        }
        output[Grid.IdxX * Rows + row] = s;
    }

    // The groups of eight outputs come one after the other, each with all fours of input rows: its weights are read from memory once and stay in the cache.
    // Four input rows at once: a weight is turned into a number once for all of them. Two sums for each input row, so that all of it stays in the processor's registers.
    private static void Q8FourImpl(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int K, int N)
    {
        const int Pair = Rows + 2 * Quads * Rows;
        int groups = N / Rows, fours = Grid.DimX / groups, group = Grid.IdxX / fours, four = Grid.IdxX - group * fours, row = Group.IdxX, pairs = K / (2 * Block), line = 4 * four * K;
        float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
        for (int p = 0; p < pairs; p++)
        {
            int at = (group * pairs + p) * Pair, both = w[at + row];
            for (int h = 0; h < 2; h++)
            {
                int first = at + Rows + h * Quads * Rows, from = line + (2 * p + h) * Block;
                float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f, b0 = 0f, b1 = 0f, b2 = 0f, b3 = 0f;
                for (int j = 0; j < Quads; j++)
                {
                    int q = w[first + j * Rows + row]; long k0 = from + j * 4, k1 = k0 + K, k2 = k1 + K, k3 = k2 + K; float v;
                    v = (q << 24) >> 24; a0 = float.MultiplyAddEstimate(v, x[k0], a0); a1 = float.MultiplyAddEstimate(v, x[k1], a1); a2 = float.MultiplyAddEstimate(v, x[k2], a2); a3 = float.MultiplyAddEstimate(v, x[k3], a3);
                    v = (q << 16) >> 24; b0 = float.MultiplyAddEstimate(v, x[k0 + 1], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 1], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 1], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 1], b3);
                    v = (q << 8) >> 24; a0 = float.MultiplyAddEstimate(v, x[k0 + 2], a0); a1 = float.MultiplyAddEstimate(v, x[k1 + 2], a1); a2 = float.MultiplyAddEstimate(v, x[k2 + 2], a2); a3 = float.MultiplyAddEstimate(v, x[k3 + 2], a3);
                    v = q >> 24; b0 = float.MultiplyAddEstimate(v, x[k0 + 3], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 3], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 3], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 3], b3);
                }
                float d = Scale(both >> (16 * h));
                s0 = float.MultiplyAddEstimate(d, a0 + b0, s0); s1 = float.MultiplyAddEstimate(d, a1 + b1, s1); s2 = float.MultiplyAddEstimate(d, a2 + b2, s2); s3 = float.MultiplyAddEstimate(d, a3 + b3, s3);
            }
        }
        int to = (4 * four * groups + group) * Rows + row;
        output[to] = s0; output[to + N] = s1; output[to + 2 * N] = s2; output[to + 3 * N] = s3;
    }

    private static void Q4FourImpl(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int K, int N)
    {
        const int Pair = Rows + Quads * Rows;
        int groups = N / Rows, fours = Grid.DimX / groups, group = Grid.IdxX / fours, four = Grid.IdxX - group * fours, row = Group.IdxX, pairs = K / (2 * Block), line = 4 * four * K;
        float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
        for (int p = 0; p < pairs; p++)
        {
            int at = (group * pairs + p) * Pair, both = w[at + row];
            for (int h = 0; h < 2; h++)
            {
                int first = at + Rows + h * (Quads / 2) * Rows, from = line + (2 * p + h) * Block;
                float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f, b0 = 0f, b1 = 0f, b2 = 0f, b3 = 0f;
                for (int j = 0; j < Quads / 2; j++)
                {
                    int q = w[first + j * Rows + row] ^ unchecked((int)0x88888888); long k0 = from + j * 4, k1 = k0 + K, k2 = k1 + K, k3 = k2 + K; float v;
                    v = (q << 28) >> 28; a0 = float.MultiplyAddEstimate(v, x[k0], a0); a1 = float.MultiplyAddEstimate(v, x[k1], a1); a2 = float.MultiplyAddEstimate(v, x[k2], a2); a3 = float.MultiplyAddEstimate(v, x[k3], a3);
                    v = (q << 24) >> 28; b0 = float.MultiplyAddEstimate(v, x[k0 + 16], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 16], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 16], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 16], b3);
                    v = (q << 20) >> 28; a0 = float.MultiplyAddEstimate(v, x[k0 + 1], a0); a1 = float.MultiplyAddEstimate(v, x[k1 + 1], a1); a2 = float.MultiplyAddEstimate(v, x[k2 + 1], a2); a3 = float.MultiplyAddEstimate(v, x[k3 + 1], a3);
                    v = (q << 16) >> 28; b0 = float.MultiplyAddEstimate(v, x[k0 + 17], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 17], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 17], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 17], b3);
                    v = (q << 12) >> 28; a0 = float.MultiplyAddEstimate(v, x[k0 + 2], a0); a1 = float.MultiplyAddEstimate(v, x[k1 + 2], a1); a2 = float.MultiplyAddEstimate(v, x[k2 + 2], a2); a3 = float.MultiplyAddEstimate(v, x[k3 + 2], a3);
                    v = (q << 8) >> 28; b0 = float.MultiplyAddEstimate(v, x[k0 + 18], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 18], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 18], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 18], b3);
                    v = (q << 4) >> 28; a0 = float.MultiplyAddEstimate(v, x[k0 + 3], a0); a1 = float.MultiplyAddEstimate(v, x[k1 + 3], a1); a2 = float.MultiplyAddEstimate(v, x[k2 + 3], a2); a3 = float.MultiplyAddEstimate(v, x[k3 + 3], a3);
                    v = q >> 28; b0 = float.MultiplyAddEstimate(v, x[k0 + 19], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 19], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 19], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 19], b3);
                }
                float d = Scale(both >> (16 * h));
                s0 = float.MultiplyAddEstimate(d, a0 + b0, s0); s1 = float.MultiplyAddEstimate(d, a1 + b1, s1); s2 = float.MultiplyAddEstimate(d, a2 + b2, s2); s3 = float.MultiplyAddEstimate(d, a3 + b3, s3);
            }
        }
        int to = (4 * four * groups + group) * Rows + row;
        output[to] = s0; output[to + N] = s1; output[to + 2 * N] = s2; output[to + 3 * N] = s3;
    }

    /// <summary>Gives the sums of the last product back; the next one makes them again. Returns the bytes. The caller has waited for queued work.</summary>
    internal long ReleaseScratch() { long freed = _sums?.LengthInBytes ?? 0; _sums?.Dispose(); _sums = null; return freed; }

    /// <inheritdoc/>
    public void Dispose() => ReleaseScratch();
}
