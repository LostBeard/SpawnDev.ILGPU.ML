using ILGPU;
using ILGPU.Runtime;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;
using W = ILGPU.Runtime.ArrayView1D<int, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The mixtures of experts of ONNX Runtime (MoE, QMoE): which experts a row of activations takes, the products with the weights of those experts, their activations and the weighted sum. Quantized weights are
/// decoded where they are multiplied and stay on the device as they are in the file.
/// </summary>
public class PackedExpertKernels(Accelerator accelerator)
{
    private const int GroupSize = 64;       // threads that share one output
    private Action<Index1D, V, V, V, Choice>? _choose;
    private Action<Index1D, V, V, V, V, Choice>? _weigh;
    private Action<Index1D, V, V, V, Act>? _activate;
    private Action<Index1D, V, V, V, int, int>? _combine;
    private Action<Index1D, V, W>? _pack;
    private Action<Index1D, V, V, V, V, V, Product>? _element;
    private Action<KernelConfig, V, V, V, V, V, Product>? _group;
    private Action<Index1D, V, W, V, V, V, Product, Bank>? _packedElement;
    private Action<KernelConfig, V, W, V, V, V, Product, Bank>? _packedGroup;

    /// <summary>How the experts of a row are chosen. Public because ILGPU's launchers, in an assembly of their own, take it; so are the others here.</summary>
    public struct Choice
    {
        /// <summary>Experts there are, and how many a row takes.</summary>
        public int Experts, Taken;
        /// <summary>1: the scores are sigmoid(router) + bias, the lower of two equal experts first; 0: the router's values, the higher first.</summary>
        public int Sigmoid;
        /// <summary>1: there is a bias an expert; 1: the weights are a table of their own; 1: the weights of a row add up to 1.</summary>
        public int Biased, Given, Normalized;
        /// <summary>What the weights are multiplied with.</summary>
        public float Factor;
    }

    /// <summary>What becomes of the first product.</summary>
    public struct Act
    {
        /// <summary>0 none, 1 ReLU, 2 GELU (tanh form), 3 SiLU, 4 squared ReLU, 5 the gate of SwiGLU.</summary>
        public int Kind;
        /// <summary>Where the factor beside the gate is: 0 there is none, 1 next to it, 2 in the second half of the row, 3 in a product of its own.</summary>
        public int Gated;
        /// <summary>Values of a row of the result; 1: the activated gate is limited instead of the gate.</summary>
        public int Inner, LimitAfter;
        /// <summary>SwiGLU's numbers.</summary>
        public float Alpha, Beta, Limit;
    }

    /// <summary>The products of rows with the matrices they name.</summary>
    public struct Product
    {
        /// <summary>Matrices a row of the input names, values of such a row, values of a result; 1: there is a bias.</summary>
        public int Taken, Inner, Columns, Bias;
    }

    /// <summary>Where the parts of the experts' packed weights are, in bytes from the begin of one buffer.</summary>
    public struct Bank
    {
        /// <summary>0: codes minus a zero point, 1: FP4 (E2M1), 2: FP8 (E4M3), 3: a float a value.</summary>
        public int Kind;
        /// <summary>Bits of a code, bytes of a row of them; 1: the rows are those of the turned matrix (the values of one input side by side).</summary>
        public int Bits, RowBytes, Turned;
        /// <summary>Values that share a scale along a row, scales of a row; rows that share one, and how many such groups an expert has.</summary>
        public int Block, Count, ScaleStep, ScaleRows;
        /// <summary>0 float, 1 fp16, 2 bf16, 3 E4M3, 4 E8M0, 5 there are none. Where they begin.</summary>
        public int ScaleKind, ScaleAt;
        /// <summary>0: <see cref="Middle"/> for all, 1: a row of packed codes a row of weights, 2: a row of them an expert. Where they begin and the bytes of such a row.</summary>
        public int Zeros, ZeroAt, ZeroBytes, Middle;
        /// <summary>Where the scale an expert (a float) is, -1: there is none.</summary>
        public int GlobalAt;
    }

    /// <summary>Experts' weights on the device.</summary>
    public sealed class Table
    {
        /// <summary>All parts of them.</summary>
        public ArrayView1D<byte, Stride1D.Dense> Bytes { get; init; }
        /// <summary>Where they are.</summary>
        public Bank Layout { get; init; }
        /// <summary>Experts, rows of the matrix of one (the values of a result), values of such a row.</summary>
        public int Experts { get; init; }
        /// <inheritdoc cref="Experts"/>
        public int Rows { get; init; }
        /// <inheritdoc cref="Experts"/>
        public int Wide { get; init; }
    }

    /// <summary>choice [rows, taken]: the best experts of each row, the best first.</summary>
    internal void Choose(V router, V bias, V choice, int rows, Choice s) { if (rows > 0) (_choose ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Choice>(ChooseImpl))(checked(rows * s.Taken), router, bias, choice, s); }

    private static float Score(V router, V bias, int row, int e, Choice s)
    {
        float x = router[row + e];
        if (s.Sigmoid != 0) { x = 1f / (1f + MathF.Exp(-x)); if (s.Biased != 0) x += bias[e]; }
        return x;
    }

    // the j-th best: as many passes as experts are better, each looks for the best of those behind the one before
    private static void ChooseImpl(Index1D i, V router, V bias, V choice, Choice s)
    {
        int row = i / s.Taken * s.Experts, place = i % s.Taken, last = -1; float lastScore = 0f;
        for (int pass = 0; pass <= place; pass++)
        {
            int best = -1; float bestScore = 0f;
            for (int e = 0; e < s.Experts; e++)
            {
                float score = Score(router, bias, row, e, s); bool behind = pass == 0 || score < lastScore || score == lastScore && (s.Sigmoid != 0 ? e > last : e < last);
                bool better = best < 0 || score > bestScore || score == bestScore && s.Sigmoid == 0;
                if (behind && better) { best = e; bestScore = score; }
            }
            if (best >= 0) { last = best; lastScore = bestScore; }
        }
        choice[i] = last < 0 ? 0 : last;
    }

    /// <summary>weights [rows, taken] of the chosen experts: parts of a softmax over all of them, sigmoids, or what <paramref name="given"/> says.</summary>
    internal void Weigh(V router, V given, V choice, V weights, int rows, Choice s) { if (rows > 0) (_weigh ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, Choice>(WeighImpl))(checked(rows * s.Taken), router, given, choice, weights, s); }

    private static float Part(V router, V given, int at, float most, Choice s)
    {
        float x;
        if (s.Given != 0) x = given[at];
        else if (s.Sigmoid != 0) x = 1f / (1f + MathF.Exp(-router[at]));
        else x = MathF.Exp(router[at] - most);
        return x;
    }

    private static void WeighImpl(Index1D i, V router, V given, V choice, V weights, Choice s)
    {
        int number = i / s.Taken, row = number * s.Experts; float most = 0f, sum = 0f;
        if (s.Given == 0 && s.Sigmoid == 0) { most = router[row]; for (int e = 1; e < s.Experts; e++) most = MathF.Max(most, router[row + e]); }
        if (s.Normalized != 0) for (int j = 0; j < s.Taken; j++) sum += Part(router, given, row + (int)choice[number * s.Taken + j], most, s);
        else if (s.Given == 0 && s.Sigmoid == 0) for (int e = 0; e < s.Experts; e++) sum += MathF.Exp(router[row + e] - most);
        else sum = 1f;
        float part = Part(router, given, row + (int)choice[i], most, s) * s.Factor;
        weights[i] = sum == 0f ? 0f : part / sum;
    }

    /// <summary>output [rows, inner] from the first product and, if the factor beside the gate has one of its own, <paramref name="beside"/>.</summary>
    internal void Activate(V gate, V beside, V output, int rows, Act s) { if (rows > 0) (_activate ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Act>(ActivateImpl))(checked(rows * s.Inner), gate, beside, output, s); }

    private static void ActivateImpl(Index1D i, V gate, V beside, V output, Act s)
    {
        int row = i / s.Inner, at = i % s.Inner; float g, l = 1f;
        if (s.Gated == 1) { g = gate[2 * i]; l = gate[2 * i + 1]; }
        else if (s.Gated == 2) { g = gate[row * 2 * s.Inner + at]; l = gate[row * 2 * s.Inner + s.Inner + at]; }
        else { g = gate[i]; if (s.Gated == 3) l = beside[i]; }
        if (s.Kind == 1) g = MathF.Max(g, 0f);
        else if (s.Kind == 2) { float x = g; g = x > 10f ? x : x < -10f ? 0f : 0.5f * x * (1f + MathF.Tanh(0.7978845608f * (x + 0.044715f * x * x * x))); }
        else if (s.Kind == 3) g = g / (1f + MathF.Exp(-g));
        else if (s.Kind == 4) { g = MathF.Max(g, 0f); g *= g; }
        else if (s.Kind == 5)
        {
            if (s.LimitAfter == 0) g = MathF.Min(g, s.Limit);
            g = g / (1f + MathF.Exp(-s.Alpha * g));
            if (s.LimitAfter != 0) g = MathF.Min(g, s.Limit);
            l = MathF.Max(-s.Limit, MathF.Min(l, s.Limit)) + s.Beta;
        }
        output[i] = g * l;
    }

    /// <summary>output [rows, wide]: the sum of the <paramref name="taken"/> results of each row, each times its weight.</summary>
    internal void Combine(V results, V weights, V output, int rows, int taken, int wide) { if (rows > 0) (_combine ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, int, int>(CombineImpl))(checked(rows * wide), results, weights, output, taken, wide); }

    private static void CombineImpl(Index1D i, V results, V weights, V output, int taken, int wide)
    {
        int first = i / wide * taken, at = i % wide; float sum = 0f;
        for (int j = 0; j < taken; j++) sum += weights[first + j] * results[(first + j) * wide + at];
        output[i] = sum;
    }

    /// <summary>Four values from 0 to 255 a word: codes that were computed, as a file has them.</summary>
    internal void Pack(V values, W words, int count) { if (count > 0) (_pack ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, W>(PackImpl))((count + 3) / 4, values, words); }

    private static void PackImpl(Index1D i, V values, W words)
    {
        int word = 0, first = 4 * i;
        for (int j = 0; j < 4; j++) if (first + j < values.IntLength) word |= ((int)values[first + j] & 255) << (8 * j);
        words[i] = word;
    }

    // Groups that share an output need memory of their own: not in WebGL, and on Wasm and the CPU a thread that does it all is the faster one
    private bool Grouped => accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU && accelerator.MaxGroupSize.X >= GroupSize;

    /// <summary>output [picks, columns]: row pick / taken of the input times the matrix [columns, inner] of the expert that choice[pick] names, plus its bias.</summary>
    internal void Multiply(V input, V weights, V choice, V bias, V output, int picks, Product s)
    {
        int count = checked(picks * s.Columns); if (count == 0) return;
        if (Grouped) (_group ??= accelerator.LoadStreamKernel<V, V, V, V, V, Product>(GroupImpl))(new KernelConfig(count, GroupSize), input, weights, choice, bias, output, s);
        else (_element ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, Product>(ElementImpl))(count, input, weights, choice, bias, output, s);
    }

    /// <inheritdoc cref="Multiply(V, V, V, V, V, int, Product)"/>
    internal void Multiply(V input, Table table, V choice, V bias, V output, int picks, Product s)
    {
        int count = checked(picks * s.Columns); if (count == 0) return; var w = table.Bytes.Cast<byte, int>(); var bank = table.Layout;
        // a thread of a group reads eight neighbours at once, which then have to share their scale
        if (Grouped && bank.Turned == 0 && (bank.Block % 8 == 0 || bank.Block >= s.Inner))
            (_packedGroup ??= accelerator.LoadStreamKernel<V, W, V, V, V, Product, Bank>(PackedGroupImpl))(new KernelConfig(count, GroupSize), input, w, choice, bias, output, s, bank);
        else (_packedElement ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, W, V, V, V, Product, Bank>(PackedElementImpl))(count, input, w, choice, bias, output, s, bank);
    }

    private static void ElementImpl(Index1D i, V input, V weights, V choice, V bias, V output, Product s)
    {
        int pick = i / s.Columns, column = i % s.Columns, row = pick / s.Taken * s.Inner, line = (int)choice[pick] * s.Columns + column, at = line * s.Inner; float sum = 0f;
        for (int k = 0; k < s.Inner; k++) sum = float.MultiplyAddEstimate(input[row + k], weights[at + k], sum);
        if (s.Bias != 0) sum += bias[line];
        output[i] = sum;
    }

    private static void GroupImpl(V input, V weights, V choice, V bias, V output, Product s)
    {
        int i = Grid.IdxX, thread = Group.IdxX, pick = i / s.Columns, column = i % s.Columns, row = pick / s.Taken * s.Inner, line = (int)choice[pick] * s.Columns + column; long at = (long)line * s.Inner; float sum = 0f;
        for (int k = 4 * thread; k < s.Inner; k += 4 * GroupSize)
            for (int j = 0; j < 4; j++) if (k + j < s.Inner) sum = float.MultiplyAddEstimate(input[row + k + j], weights[at + k + j], sum);
        if (thread == 0 && s.Bias != 0) sum += bias[line];
        Total(output, i, thread, sum);
    }

    // The sum of the threads' sums
    private static void Total(V output, int i, int thread, float sum)
    {
        var sums = SharedMemory.Allocate<float>(GroupSize); sums[thread] = sum; Group.Barrier();
        for (int stride = GroupSize / 2; stride > 0; stride >>= 1) { if (thread < stride) sums[thread] += sums[thread + stride]; Group.Barrier(); }
        if (thread == 0) output[i] = sums[0];
    }

    private static int Shifted(int word, int by) => (int)((uint)word >> by);

    /// <summary>The 32 bits from byte <paramref name="at"/> on.</summary>
    private static int Read(W w, int at)
    {
        int shift = (at & 3) << 3, word = Shifted(w[at >> 2], shift);
        if (shift != 0) word |= w[(at >> 2) + 1] << (32 - shift);
        return word;
    }

    /// <summary>Code <paramref name="index"/> of those that begin at byte <paramref name="at"/>.</summary>
    private static int Code(W w, int at, int index, int bits)
    {
        int bit = index * bits; return Shifted(Read(w, at + (bit >> 3)), bit & 7) & ((1 << bits) - 1);
    }

    private static float E4M3(int code)
    {
        int exponent = (code >> 3) & 15, rest = code & 7; float value = exponent == 0 ? rest * 0.001953125f : Interop.IntAsFloat((uint)(((exponent + 120) << 23) | (rest << 20)));
        return (code & 128) != 0 ? -value : value;
    }

    private static float E2M1(int code)
    {
        int size = code & 7; float value = size < 4 ? 0.5f * size : size == 7 ? 6f : size - 2;
        return (code & 8) != 0 ? -value : value;
    }

    /// <summary>What <paramref name="code"/> stands for before its scale.</summary>
    private static float Meaning(int code, float zero, int kind)
    {
        float value = code - zero;
        if (kind == 1) value = E2M1(code); else if (kind == 2) value = E4M3(code);
        return value;
    }

    /// <summary>The scale of the values around <paramref name="k"/> in row <paramref name="n"/> of an expert.</summary>
    private static float Scale(W w, int expert, int n, int k, Bank b)
    {
        int index = (expert * b.ScaleRows + n / b.ScaleStep) * b.Count + k / b.Block; float scale = 1f;
        if (b.ScaleKind == 0) scale = Interop.IntAsFloat((uint)w[(b.ScaleAt >> 2) + index]);
        else if (b.ScaleKind == 1) scale = FusedDequantMatMul.HalfBits(Read(w, b.ScaleAt + 2 * index) & 0xFFFF);
        else if (b.ScaleKind == 2) scale = Interop.IntAsFloat((uint)(Read(w, b.ScaleAt + 2 * index) << 16));
        else if (b.ScaleKind == 3) scale = E4M3(Read(w, b.ScaleAt + index) & 255);
        else if (b.ScaleKind == 4) scale = Interop.IntAsFloat((uint)((Read(w, b.ScaleAt + index) & 255) << 23));
        if (b.GlobalAt >= 0) scale *= Interop.IntAsFloat((uint)w[(b.GlobalAt >> 2) + expert]);
        return scale;
    }

    private static float Zero(W w, int expert, int n, int k, int columns, Bank b)
    {
        float zero = b.Middle;
        if (b.Zeros == 1) zero = Code(w, b.ZeroAt + (expert * columns + n) * b.ZeroBytes, k / b.Block, b.Bits);
        else if (b.Zeros == 2) zero = Code(w, b.ZeroAt + expert * b.ZeroBytes, n, b.Bits);
        return zero;
    }

    // a thread an output, a value at a time: every form of the weights
    private static void PackedElementImpl(Index1D i, V input, W w, V choice, V bias, V output, Product s, Bank b)
    {
        int pick = i / s.Columns, n = i % s.Columns, row = pick / s.Taken * s.Inner, expert = (int)choice[pick], codes = b.Turned != 0 ? expert * s.Inner * b.RowBytes : (expert * s.Columns + n) * b.RowBytes, block = -1; float sum = 0f, scale = 0f, zero = 0f;
        for (int k = 0; k < s.Inner; k++)
        {
            int now = k / b.Block; if (now != block) { block = now; scale = Scale(w, expert, n, k, b); zero = Zero(w, expert, n, k, s.Columns, b); }
            float value;
            if (b.Kind == 3) value = Interop.IntAsFloat((uint)w[(codes >> 2) + k]);
            else value = Meaning(b.Turned != 0 ? Code(w, codes + k * b.RowBytes, n, b.Bits) : Code(w, codes, k, b.Bits), zero, b.Kind);
            sum = float.MultiplyAddEstimate(input[row + k], value * scale, sum);
        }
        if (s.Bias != 0) sum += bias[expert * s.Columns + n];
        output[i] = sum;
    }

    private static void PackedGroupImpl(V input, W w, V choice, V bias, V output, Product s, Bank b)
    {
        int i = Grid.IdxX, thread = Group.IdxX, pick = i / s.Columns, n = i % s.Columns, row = pick / s.Taken * s.Inner, expert = (int)choice[pick], codes = (expert * s.Columns + n) * b.RowBytes, mask = (1 << b.Bits) - 1; float sum = 0f;
        for (int k = 8 * thread; k < s.Inner; k += 8 * GroupSize)
        {
            float scale = Scale(w, expert, n, k, b), zero = Zero(w, expert, n, k, s.Columns, b), part = 0f;
            if (b.Kind == 3) { for (int j = 0; j < 8; j++) if (k + j < s.Inner) part += input[row + k + j] * Interop.IntAsFloat((uint)w[(codes >> 2) + k + j]); }
            else
            {
                // eight codes have one to eight bytes
                int at = codes + (k >> 3) * b.Bits, low = Read(w, at), high = b.Bits == 8 && k + 4 < s.Inner ? Read(w, at + 4) : Shifted(low, (4 * b.Bits) & 31);
                for (int j = 0; j < 4; j++)
                {
                    if (k + j < s.Inner) part += input[row + k + j] * Meaning(Shifted(low, j * b.Bits) & mask, zero, b.Kind);
                    if (k + 4 + j < s.Inner) part += input[row + k + 4 + j] * Meaning(Shifted(high, j * b.Bits) & mask, zero, b.Kind);
                }
            }
            sum = float.MultiplyAddEstimate(part, scale, sum);
        }
        if (thread == 0 && s.Bias != 0) sum += bias[expert * s.Columns + n];
        Total(output, i, thread, sum);
    }
}
