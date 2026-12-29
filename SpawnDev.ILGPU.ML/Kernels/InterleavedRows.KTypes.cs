using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using FV = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;
using IV = ILGPU.Runtime.ArrayView1D<int, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

// Q5_0, Q4_K, Q5_K and Q6_K in rows of eight. Q5_0 is ordered as Q8_0 and Q4_0 are. The K types keep a block of 256 values as the file has it, but a word of each of the eight rows stands beside the others'; Q6_K's blocks end in half a
// word (the scale), and those eight halves are the unit's last four words. F16 and BF16: a word holds two values of a row, the next word two of the next row. A decoded value is a whole number; scales are multiplied in at the end of a sub-block.
public sealed partial class InterleavedRows
{
    private const int Q6Unit = 52 * Rows + Rows / 2;

    /// <summary>What Q5_K has and Q4_K has not: a fifth bit for each value. A block is <see cref="Words"/> words, the last 32 of them the low four bits.</summary>
    private interface IFifth
    {
        static abstract int Words { get; }
        /// <summary>The fifth bits of the four values of word j in sub-block <paramref name="sub"/>, at bit 4 of their bytes.</summary>
        static abstract int Of(IV w, int at, int j, int sub);
    }
    private struct FourBits : IFifth { public static int Words => 36; public static int Of(IV w, int at, int j, int sub) => 0; }
    private struct FiveBits : IFifth { public static int Words => 44; public static int Of(IV w, int at, int j, int sub) => ((w[at + (4 + j) * Rows] >> sub) & 0x01010101) << 4; }

    private interface ISixteen { static abstract float Of(int half); }
    private struct OfF16 : ISixteen { public static float Of(int half) => Scale(half); }
    private struct OfBF16 : ISixteen { public static float Of(int half) => Interop.IntAsFloat((uint)half << 16); }

    /// <summary>
    /// Matrices of 16-bit numbers that can be in this layout go from <paramref name="lowP"/> to <paramref name="quantized"/>: kept as the file has them until they are ordered, and multiplied by this class. The others stay with the products
    /// that read a transposed matrix of such numbers.
    /// </summary>
    internal static void Take16Bit(Accelerator accelerator, Graph.ModelGraph graph, Dictionary<string, GGUFQuantizedWeight> quantized, Dictionary<string, GGUFLowPWeight> lowP)
    {
        static GGMLType TypeOf(GGUFLowPWeight w) => w.DType == Tensors.TensorDataType.BFloat16 ? GGMLType.BF16 : GGMLType.F16;
        foreach (string name in Of(accelerator, graph, lowP.Keys.ToArray(), n => TypeOf(lowP[n]), n => lowP[n] is { StreamOffset: >= 0 } s ? s.StreamOffset : lowP[n].Bytes).Keys)
            if (lowP.Remove(name, out var w)) quantized[name] = new GGUFQuantizedWeight(w.Bytes, TypeOf(w), w.StreamOffset, w.StreamByteSize);
    }

    private Action<KernelConfig, FV, IV, FV, int, int>? _f16, _f16Four, _bf16, _bf16Four, _q5, _q5Four, _q6K, _q6KFour;
    private Action<KernelConfig, FV, IV, FV, FV, int, int>? _q4K, _q4KFour, _q5K, _q5KFour;
    private Action<Index1D, FV, FV>? _sum32;
    private Action<Index1D, ArrayView1D<short, Stride1D.Dense>, IV, int, int>? _orderK;
    private MemoryBuffer1D<float, Stride1D.Dense>? _sums;

    private void ForwardWithSums(FV input, IV w, FV output, int M, int K, int N, GGMLType type)
    {
        int count = checked(M * (K / 32)); if (_sums == null || _sums.Length < count) { _sums?.Dispose(); _sums = _accelerator.Allocate1D<float>(count); }      // work still queued on the old one is finished before it goes
        (_sum32 ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, FV, FV>(Sum32Impl))(count, input, _sums.View.SubView(0, count));
        int fours = M / 4, rest = M - 4 * fours, groups = N / Rows; bool four = type == GGMLType.Q4_K;
        Action<KernelConfig, FV, IV, FV, FV, int, int> Load(Action<FV, IV, FV, FV, int, int> kernel) => _accelerator.LoadStreamKernel(kernel);
        if (fours > 0) (four ? _q4KFour ??= Load(KFourImpl<FourBits>) : _q5KFour ??= Load(KFourImpl<FiveBits>))(new KernelConfig(checked(fours * groups), Rows), input, w, output, _sums.View, K, N);
        if (rest > 0) (four ? _q4K ??= Load(KOneImpl<FourBits>) : _q5K ??= Load(KOneImpl<FiveBits>))(new KernelConfig(checked(rest * groups), Rows), input.SubView(4L * fours * K, (long)rest * K), w, output.SubView(4L * fours * N, (long)rest * N),
            _sums.View.SubView(4L * fours * (K / 32), (long)rest * (K / 32)), K, N);
    }

    // The minimum of a sub-block is the same for its 32 values, so it meets the sum of their inputs.
    private static void Sum32Impl(Index1D i, FV x, FV sums) { float s = 0f; for (int j = 0; j < 32; j++) s += x[i * 32 + j]; sums[i] = s; }

    // Word i of a K type's new order from the halves of the file's: halves a block, odd for Q6_K.
    private static void OrderKImpl(Index1D i, ArrayView1D<short, Stride1D.Dense> file, IV w, int blocks, int halves)
    {
        int whole = halves / 2 * Rows, size = halves * Rows / 2, unit = i / size, t = i % size, group = unit / blocks, s = unit % blocks, low, high;
        if (t < whole) { low = ((group * Rows + t % Rows) * blocks + s) * halves + 2 * (t / Rows); high = low + 1; }
        else { low = ((group * Rows + 2 * (t - whole)) * blocks + s) * halves + halves - 1; high = low + blocks * halves; }
        w[i] = (file[low] & 0xffff) | (file[high] << 16);
    }

    // One value of a K type or of Q5_0: row n, column c of its matrix.
    private static float ValueOf(IV w, int n, int c, int width, int type)
    {
        int group = n / Rows, row = n % Rows, r = c % 256, b = 8 * (c % 4);
        if (type == (int)GGMLType.F16 || type == (int)GGMLType.BF16)
        {
            int half = w[(group * (width / 2) + c / 2) * Rows + row] >> (16 * (c % 2));
            return type == (int)GGMLType.F16 ? OfF16.Of(half) : OfBF16.Of(half);
        }
        if (type == (int)GGMLType.Q5_0)
        {
            int at = (group * (width / 64) + c / 64) * 11 * Rows + row, h = c / 32 % 2, v = c % 32, first = at + (1 + 5 * h) * Rows;
            return ((((w[first + (1 + v % 16 / 4) * Rows] >> (b + v / 16 * 4)) & 15) | (((w[first] >> v) & 1) << 4)) - 16) * Scale(w[at] >> (16 * h));
        }
        if (type == (int)GGMLType.Q6_K)
        {
            int start = (group * (width / 256) + c / 256) * Q6Unit, at = start + row, h = r / 128, part = r % 128 / 32, v = r % 32, which = v / 16 + 2 * part;
            int q = ((w[at + (16 * h + 8 * (part % 2) + v / 4) * Rows] >> (b + part / 2 * 4)) & 15) | (((w[at + (32 + 8 * h + v / 4) * Rows] >> (b + 2 * part)) & 3) << 4);
            int scale = (w[at + (48 + 2 * h + which / 4) * Rows] << (24 - 8 * (which % 4))) >> 24;
            return Scale(w[start + 52 * Rows + row / 2] >> (16 * (row % 2))) * scale * (q - 32);
        }
        else
        {
            int words = type == (int)GGMLType.Q5_K ? 44 : 36, at = (group * (width / 256) + c / 256) * words * Rows + row, sub = r / 32, j = r % 32 / 4, u = 8 * (sub % 4);
            int one = w[at + Rows], two = w[at + 2 * Rows], three = w[at + 3 * Rows], q = (w[at + (words - 32 + 8 * (sub / 2) + j) * Rows] >> (b + sub % 2 * 4)) & 15;
            if (words == 44) q |= ((w[at + (4 + j) * Rows] >> (b + sub)) & 1) << 4;
            int scale = sub < 4 ? (one >> u) & 63 : ((three >> u) & 15) | ((one >> (u + 2)) & 48), least = sub < 4 ? (two >> u) & 63 : ((three >> (u + 4)) & 15) | ((two >> (u + 2)) & 48);
            return Scale(w[at]) * scale * q - Scale(w[at] >> 16) * least;
        }
    }

    private static void GatherKImpl(Index1D i, IV w, FV indices, FV output, int width, int rows, int type)
    {
        int at = i / width, column = i - at * width, n = (int)indices[at]; if (n < 0) n += rows;
        output[i] = n < 0 || n >= rows ? 0f : ValueOf(w, n, column, width, type);
    }
    private Action<Index1D, IV, FV, FV, int, int, int>? _gatherK;

    private static void KFourImpl<T>(FV x, IV w, FV output, FV sums, int K, int N) where T : struct, IFifth
    {
        int groups = N / Rows, fours = Grid.DimX / groups, group = Grid.IdxX / fours, four = Grid.IdxX - group * fours, row = Group.IdxX, blocks = K / 256, line = 4 * four * K;
        float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
        for (int s = 0; s < blocks; s++)
        {
            int at = (group * blocks + s) * T.Words * Rows + row, both = w[at], one = w[at + Rows], two = w[at + 2 * Rows], three = w[at + 3 * Rows];
            // the scales and minimums of the sub-blocks 0 to 3 and 4 to 7, a byte each
            int scales0 = one & 0x3f3f3f3f, scales1 = (three & 0x0f0f0f0f) | ((one >> 2) & 0x30303030), mins0 = two & 0x3f3f3f3f, mins1 = ((three >> 4) & 0x0f0f0f0f) | ((two >> 2) & 0x30303030);
            float e0 = 0f, e1 = 0f, e2 = 0f, e3 = 0f, f0 = 0f, f1 = 0f, f2 = 0f, f3 = 0f;
            for (int c = 0; c < 4; c++)
            {
                int scales = (c < 2 ? scales0 : scales1) >> (16 * (c & 1)), mins = (c < 2 ? mins0 : mins1) >> (16 * (c & 1)), from = line + 256 * s + 64 * c;
                float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f, b0 = 0f, b1 = 0f, b2 = 0f, b3 = 0f;
                for (int j = 0; j < 8; j++)
                {
                    int q = w[at + (T.Words - 32 + 8 * c + j) * Rows], low = (q & 0x0f0f0f0f) | T.Of(w, at, j, 2 * c), high = ((q >> 4) & 0x0f0f0f0f) | T.Of(w, at, j, 2 * c + 1); long k0 = from + 4 * j, k1 = k0 + K, k2 = k1 + K, k3 = k2 + K; float v;
                    v = low & 255; a0 = float.MultiplyAddEstimate(v, x[k0], a0); a1 = float.MultiplyAddEstimate(v, x[k1], a1); a2 = float.MultiplyAddEstimate(v, x[k2], a2); a3 = float.MultiplyAddEstimate(v, x[k3], a3);
                    v = (low >> 8) & 255; a0 = float.MultiplyAddEstimate(v, x[k0 + 1], a0); a1 = float.MultiplyAddEstimate(v, x[k1 + 1], a1); a2 = float.MultiplyAddEstimate(v, x[k2 + 1], a2); a3 = float.MultiplyAddEstimate(v, x[k3 + 1], a3);
                    v = (low >> 16) & 255; a0 = float.MultiplyAddEstimate(v, x[k0 + 2], a0); a1 = float.MultiplyAddEstimate(v, x[k1 + 2], a1); a2 = float.MultiplyAddEstimate(v, x[k2 + 2], a2); a3 = float.MultiplyAddEstimate(v, x[k3 + 2], a3);
                    v = (low >> 24) & 255; a0 = float.MultiplyAddEstimate(v, x[k0 + 3], a0); a1 = float.MultiplyAddEstimate(v, x[k1 + 3], a1); a2 = float.MultiplyAddEstimate(v, x[k2 + 3], a2); a3 = float.MultiplyAddEstimate(v, x[k3 + 3], a3);
                    v = high & 255; b0 = float.MultiplyAddEstimate(v, x[k0 + 32], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 32], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 32], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 32], b3);
                    v = (high >> 8) & 255; b0 = float.MultiplyAddEstimate(v, x[k0 + 33], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 33], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 33], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 33], b3);
                    v = (high >> 16) & 255; b0 = float.MultiplyAddEstimate(v, x[k0 + 34], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 34], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 34], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 34], b3);
                    v = (high >> 24) & 255; b0 = float.MultiplyAddEstimate(v, x[k0 + 35], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 35], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 35], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 35], b3);
                }
                float scaleA = scales & 63, scaleB = (scales >> 8) & 63, minA = mins & 63, minB = (mins >> 8) & 63; int u0 = from / 32, u1 = u0 + K / 32, u2 = u1 + K / 32, u3 = u2 + K / 32;
                e0 += scaleA * a0 + scaleB * b0; f0 += minA * sums[u0] + minB * sums[u0 + 1];
                e1 += scaleA * a1 + scaleB * b1; f1 += minA * sums[u1] + minB * sums[u1 + 1];
                e2 += scaleA * a2 + scaleB * b2; f2 += minA * sums[u2] + minB * sums[u2 + 1];
                e3 += scaleA * a3 + scaleB * b3; f3 += minA * sums[u3] + minB * sums[u3 + 1];
            }
            float d = Scale(both), least = Scale(both >> 16);
            s0 += d * e0 - least * f0; s1 += d * e1 - least * f1; s2 += d * e2 - least * f2; s3 += d * e3 - least * f3;
        }
        int to = (4 * four * groups + group) * Rows + row;
        output[to] = s0; output[to + N] = s1; output[to + 2 * N] = s2; output[to + 3 * N] = s3;
    }

    private static void KOneImpl<T>(FV x, IV w, FV output, FV sums, int K, int N) where T : struct, IFifth
    {
        int groups = N / Rows, m = Grid.IdxX / groups, group = Grid.IdxX - m * groups, row = Group.IdxX, blocks = K / 256, line = m * K;
        float s0 = 0f;
        for (int s = 0; s < blocks; s++)
        {
            int at = (group * blocks + s) * T.Words * Rows + row, both = w[at], one = w[at + Rows], two = w[at + 2 * Rows], three = w[at + 3 * Rows];
            // the scales and minimums of the sub-blocks 0 to 3 and 4 to 7, a byte each
            int scales0 = one & 0x3f3f3f3f, scales1 = (three & 0x0f0f0f0f) | ((one >> 2) & 0x30303030), mins0 = two & 0x3f3f3f3f, mins1 = ((three >> 4) & 0x0f0f0f0f) | ((two >> 2) & 0x30303030);
            float e0 = 0f, f0 = 0f;
            for (int c = 0; c < 4; c++)
            {
                int scales = (c < 2 ? scales0 : scales1) >> (16 * (c & 1)), mins = (c < 2 ? mins0 : mins1) >> (16 * (c & 1)), from = line + 256 * s + 64 * c;
                float a0 = 0f, b0 = 0f;
                for (int j = 0; j < 8; j++)
                {
                    int q = w[at + (T.Words - 32 + 8 * c + j) * Rows], low = (q & 0x0f0f0f0f) | T.Of(w, at, j, 2 * c), high = ((q >> 4) & 0x0f0f0f0f) | T.Of(w, at, j, 2 * c + 1); long k0 = from + 4 * j; float v;
                    v = low & 255; a0 = float.MultiplyAddEstimate(v, x[k0], a0);
                    v = (low >> 8) & 255; a0 = float.MultiplyAddEstimate(v, x[k0 + 1], a0);
                    v = (low >> 16) & 255; a0 = float.MultiplyAddEstimate(v, x[k0 + 2], a0);
                    v = (low >> 24) & 255; a0 = float.MultiplyAddEstimate(v, x[k0 + 3], a0);
                    v = high & 255; b0 = float.MultiplyAddEstimate(v, x[k0 + 32], b0);
                    v = (high >> 8) & 255; b0 = float.MultiplyAddEstimate(v, x[k0 + 33], b0);
                    v = (high >> 16) & 255; b0 = float.MultiplyAddEstimate(v, x[k0 + 34], b0);
                    v = (high >> 24) & 255; b0 = float.MultiplyAddEstimate(v, x[k0 + 35], b0);
                }
                float scaleA = scales & 63, scaleB = (scales >> 8) & 63, minA = mins & 63, minB = (mins >> 8) & 63; int u0 = from / 32;
                e0 += scaleA * a0 + scaleB * b0; f0 += minA * sums[u0] + minB * sums[u0 + 1];
            }
            float d = Scale(both), least = Scale(both >> 16);
            s0 += d * e0 - least * f0;
        }
        output[Grid.IdxX * Rows + row] = s0;
    }

    private static void Q6KFourImpl(FV x, IV w, FV output, int K, int N)
    {
        int groups = N / Rows, fours = Grid.DimX / groups, group = Grid.IdxX / fours, four = Grid.IdxX - group * fours, row = Group.IdxX, blocks = K / 256, line = 4 * four * K;
        float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
        for (int s = 0; s < blocks; s++)
        {
            int start = (group * blocks + s) * Q6Unit, at = start + row;
            float e0 = 0f, e1 = 0f, e2 = 0f, e3 = 0f;
            for (int part = 0; part < 8; part++)       // 16 values of a scale and the 16 that are 64 further
            {
                int h = part >> 2, side = (part >> 1) & 1, e = part & 1, which = part & 3, from = line + 256 * s + 128 * h + 32 * side + 16 * e;
                float scaleA = (w[at + (48 + 2 * h) * Rows] << (24 - 8 * which)) >> 24, scaleB = (w[at + (49 + 2 * h) * Rows] << (24 - 8 * which)) >> 24;
                float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f, b0 = 0f, b1 = 0f, b2 = 0f, b3 = 0f;
                for (int j = 0; j < 4; j++)
                {
                    int q = w[at + (16 * h + 8 * side + 4 * e + j) * Rows], two = w[at + (32 + 8 * h + 4 * e + j) * Rows] >> (2 * side);
                    int low = ((q & 0x0f0f0f0f) | ((two & 0x03030303) << 4)) ^ 0x20202020, high = (((q >> 4) & 0x0f0f0f0f) | (two & 0x30303030)) ^ 0x20202020; long k0 = from + 4 * j, k1 = k0 + K, k2 = k1 + K, k3 = k2 + K; float v;
                    v = (low << 26) >> 26; a0 = float.MultiplyAddEstimate(v, x[k0], a0); a1 = float.MultiplyAddEstimate(v, x[k1], a1); a2 = float.MultiplyAddEstimate(v, x[k2], a2); a3 = float.MultiplyAddEstimate(v, x[k3], a3);
                    v = (low << 18) >> 26; a0 = float.MultiplyAddEstimate(v, x[k0 + 1], a0); a1 = float.MultiplyAddEstimate(v, x[k1 + 1], a1); a2 = float.MultiplyAddEstimate(v, x[k2 + 1], a2); a3 = float.MultiplyAddEstimate(v, x[k3 + 1], a3);
                    v = (low << 10) >> 26; a0 = float.MultiplyAddEstimate(v, x[k0 + 2], a0); a1 = float.MultiplyAddEstimate(v, x[k1 + 2], a1); a2 = float.MultiplyAddEstimate(v, x[k2 + 2], a2); a3 = float.MultiplyAddEstimate(v, x[k3 + 2], a3);
                    v = (low << 2) >> 26; a0 = float.MultiplyAddEstimate(v, x[k0 + 3], a0); a1 = float.MultiplyAddEstimate(v, x[k1 + 3], a1); a2 = float.MultiplyAddEstimate(v, x[k2 + 3], a2); a3 = float.MultiplyAddEstimate(v, x[k3 + 3], a3);
                    v = (high << 26) >> 26; b0 = float.MultiplyAddEstimate(v, x[k0 + 64], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 64], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 64], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 64], b3);
                    v = (high << 18) >> 26; b0 = float.MultiplyAddEstimate(v, x[k0 + 65], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 65], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 65], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 65], b3);
                    v = (high << 10) >> 26; b0 = float.MultiplyAddEstimate(v, x[k0 + 66], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 66], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 66], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 66], b3);
                    v = (high << 2) >> 26; b0 = float.MultiplyAddEstimate(v, x[k0 + 67], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 67], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 67], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 67], b3);
                }
                e0 += scaleA * a0 + scaleB * b0; e1 += scaleA * a1 + scaleB * b1; e2 += scaleA * a2 + scaleB * b2; e3 += scaleA * a3 + scaleB * b3;
            }
            float d = Scale(w[start + 52 * Rows + row / 2] >> (16 * (row & 1)));
            s0 = float.MultiplyAddEstimate(d, e0, s0); s1 = float.MultiplyAddEstimate(d, e1, s1); s2 = float.MultiplyAddEstimate(d, e2, s2); s3 = float.MultiplyAddEstimate(d, e3, s3);
        }
        int to = (4 * four * groups + group) * Rows + row;
        output[to] = s0; output[to + N] = s1; output[to + 2 * N] = s2; output[to + 3 * N] = s3;
    }

    private static void Q6KOneImpl(FV x, IV w, FV output, int K, int N)
    {
        int groups = N / Rows, m = Grid.IdxX / groups, group = Grid.IdxX - m * groups, row = Group.IdxX, blocks = K / 256, line = m * K;
        float s0 = 0f;
        for (int s = 0; s < blocks; s++)
        {
            int start = (group * blocks + s) * Q6Unit, at = start + row;
            float e0 = 0f;
            for (int part = 0; part < 8; part++)       // 16 values of a scale and the 16 that are 64 further
            {
                int h = part >> 2, side = (part >> 1) & 1, e = part & 1, which = part & 3, from = line + 256 * s + 128 * h + 32 * side + 16 * e;
                float scaleA = (w[at + (48 + 2 * h) * Rows] << (24 - 8 * which)) >> 24, scaleB = (w[at + (49 + 2 * h) * Rows] << (24 - 8 * which)) >> 24;
                float a0 = 0f, b0 = 0f;
                for (int j = 0; j < 4; j++)
                {
                    int q = w[at + (16 * h + 8 * side + 4 * e + j) * Rows], two = w[at + (32 + 8 * h + 4 * e + j) * Rows] >> (2 * side);
                    int low = ((q & 0x0f0f0f0f) | ((two & 0x03030303) << 4)) ^ 0x20202020, high = (((q >> 4) & 0x0f0f0f0f) | (two & 0x30303030)) ^ 0x20202020; long k0 = from + 4 * j; float v;
                    v = (low << 26) >> 26; a0 = float.MultiplyAddEstimate(v, x[k0], a0);
                    v = (low << 18) >> 26; a0 = float.MultiplyAddEstimate(v, x[k0 + 1], a0);
                    v = (low << 10) >> 26; a0 = float.MultiplyAddEstimate(v, x[k0 + 2], a0);
                    v = (low << 2) >> 26; a0 = float.MultiplyAddEstimate(v, x[k0 + 3], a0);
                    v = (high << 26) >> 26; b0 = float.MultiplyAddEstimate(v, x[k0 + 64], b0);
                    v = (high << 18) >> 26; b0 = float.MultiplyAddEstimate(v, x[k0 + 65], b0);
                    v = (high << 10) >> 26; b0 = float.MultiplyAddEstimate(v, x[k0 + 66], b0);
                    v = (high << 2) >> 26; b0 = float.MultiplyAddEstimate(v, x[k0 + 67], b0);
                }
                e0 += scaleA * a0 + scaleB * b0;
            }
            float d = Scale(w[start + 52 * Rows + row / 2] >> (16 * (row & 1)));
            s0 = float.MultiplyAddEstimate(d, e0, s0);
        }
        output[Grid.IdxX * Rows + row] = s0;
    }

    private static void SixteenFourImpl<T>(FV x, IV w, FV output, int K, int N) where T : struct, ISixteen
    {
        int groups = N / Rows, fours = Grid.DimX / groups, group = Grid.IdxX / fours, four = Grid.IdxX - group * fours, row = Group.IdxX, line = 4 * four * K, at = group * (K / 2) * Rows + row;
        float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f, b0 = 0f, b1 = 0f, b2 = 0f, b3 = 0f;
        for (int j = 0; j < K / 2; j++)
        {
            int q = w[at + j * Rows]; long k0 = line + 2 * j, k1 = k0 + K, k2 = k1 + K, k3 = k2 + K; float v;
            v = T.Of(q); a0 = float.MultiplyAddEstimate(v, x[k0], a0); a1 = float.MultiplyAddEstimate(v, x[k1], a1); a2 = float.MultiplyAddEstimate(v, x[k2], a2); a3 = float.MultiplyAddEstimate(v, x[k3], a3);
            v = T.Of(q >> 16); b0 = float.MultiplyAddEstimate(v, x[k0 + 1], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 1], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 1], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 1], b3);
        }
        int to = (4 * four * groups + group) * Rows + row;
        output[to] = a0 + b0; output[to + N] = a1 + b1; output[to + 2 * N] = a2 + b2; output[to + 3 * N] = a3 + b3;
    }

    private static void SixteenOneImpl<T>(FV x, IV w, FV output, int K, int N) where T : struct, ISixteen
    {
        int groups = N / Rows, m = Grid.IdxX / groups, group = Grid.IdxX - m * groups, row = Group.IdxX, line = m * K, at = group * (K / 2) * Rows + row;
        float a0 = 0f, b0 = 0f;
        for (int j = 0; j < K / 2; j++)
        {
            int q = w[at + j * Rows]; long k0 = line + 2 * j; float v;
            v = T.Of(q); a0 = float.MultiplyAddEstimate(v, x[k0], a0);
            v = T.Of(q >> 16); b0 = float.MultiplyAddEstimate(v, x[k0 + 1], b0);
        }
        output[Grid.IdxX * Rows + row] = a0 + b0;
    }

    private static void Q5FourImpl(FV x, IV w, FV output, int K, int N)
    {
        int groups = N / Rows, fours = Grid.DimX / groups, group = Grid.IdxX / fours, four = Grid.IdxX - group * fours, row = Group.IdxX, blocks = K / (2 * Block), line = 4 * four * K;
        float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
        for (int p = 0; p < blocks; p++)
        {
            int at = (group * blocks + p) * 11 * Rows + row, both = w[at];
            for (int h = 0; h < 2; h++)
            {
                int first = at + (1 + 5 * h) * Rows, missing = ~w[first], lows = (missing & 0xffff) << 4, highs = ((missing >> 16) & 0xffff) << 4, from = line + (2 * p + h) * Block;     // a value whose fifth bit is missing is 16 less
                float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f, b0 = 0f, b1 = 0f, b2 = 0f, b3 = 0f;
                for (int j = 0; j < 4; j++)
                {
                    int q = w[first + (1 + j) * Rows], low = lows >> (4 * j), high = highs >> (4 * j); long k0 = from + 4 * j, k1 = k0 + K, k2 = k1 + K, k3 = k2 + K; float v;
                    v = (q & 15) - (low & 16); a0 = float.MultiplyAddEstimate(v, x[k0], a0); a1 = float.MultiplyAddEstimate(v, x[k1], a1); a2 = float.MultiplyAddEstimate(v, x[k2], a2); a3 = float.MultiplyAddEstimate(v, x[k3], a3);
                    v = ((q >> 8) & 15) - ((low >> 1) & 16); a0 = float.MultiplyAddEstimate(v, x[k0 + 1], a0); a1 = float.MultiplyAddEstimate(v, x[k1 + 1], a1); a2 = float.MultiplyAddEstimate(v, x[k2 + 1], a2); a3 = float.MultiplyAddEstimate(v, x[k3 + 1], a3);
                    v = ((q >> 16) & 15) - ((low >> 2) & 16); a0 = float.MultiplyAddEstimate(v, x[k0 + 2], a0); a1 = float.MultiplyAddEstimate(v, x[k1 + 2], a1); a2 = float.MultiplyAddEstimate(v, x[k2 + 2], a2); a3 = float.MultiplyAddEstimate(v, x[k3 + 2], a3);
                    v = ((q >> 24) & 15) - ((low >> 3) & 16); a0 = float.MultiplyAddEstimate(v, x[k0 + 3], a0); a1 = float.MultiplyAddEstimate(v, x[k1 + 3], a1); a2 = float.MultiplyAddEstimate(v, x[k2 + 3], a2); a3 = float.MultiplyAddEstimate(v, x[k3 + 3], a3);
                    v = ((q >> 4) & 15) - (high & 16); b0 = float.MultiplyAddEstimate(v, x[k0 + 16], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 16], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 16], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 16], b3);
                    v = ((q >> 12) & 15) - ((high >> 1) & 16); b0 = float.MultiplyAddEstimate(v, x[k0 + 17], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 17], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 17], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 17], b3);
                    v = ((q >> 20) & 15) - ((high >> 2) & 16); b0 = float.MultiplyAddEstimate(v, x[k0 + 18], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 18], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 18], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 18], b3);
                    v = ((q >> 28) & 15) - ((high >> 3) & 16); b0 = float.MultiplyAddEstimate(v, x[k0 + 19], b0); b1 = float.MultiplyAddEstimate(v, x[k1 + 19], b1); b2 = float.MultiplyAddEstimate(v, x[k2 + 19], b2); b3 = float.MultiplyAddEstimate(v, x[k3 + 19], b3);
                }
                float d = Scale(both >> (16 * h)); s0 = float.MultiplyAddEstimate(d, a0 + b0, s0); s1 = float.MultiplyAddEstimate(d, a1 + b1, s1); s2 = float.MultiplyAddEstimate(d, a2 + b2, s2); s3 = float.MultiplyAddEstimate(d, a3 + b3, s3);
            }
        }
        int to = (4 * four * groups + group) * Rows + row;
        output[to] = s0; output[to + N] = s1; output[to + 2 * N] = s2; output[to + 3 * N] = s3;
    }

    private static void Q5OneImpl(FV x, IV w, FV output, int K, int N)
    {
        int groups = N / Rows, m = Grid.IdxX / groups, group = Grid.IdxX - m * groups, row = Group.IdxX, blocks = K / (2 * Block), line = m * K;
        float s0 = 0f;
        for (int p = 0; p < blocks; p++)
        {
            int at = (group * blocks + p) * 11 * Rows + row, both = w[at];
            for (int h = 0; h < 2; h++)
            {
                int first = at + (1 + 5 * h) * Rows, missing = ~w[first], lows = (missing & 0xffff) << 4, highs = ((missing >> 16) & 0xffff) << 4, from = line + (2 * p + h) * Block;     // a value whose fifth bit is missing is 16 less
                float a0 = 0f, b0 = 0f;
                for (int j = 0; j < 4; j++)
                {
                    int q = w[first + (1 + j) * Rows], low = lows >> (4 * j), high = highs >> (4 * j); long k0 = from + 4 * j; float v;
                    v = (q & 15) - (low & 16); a0 = float.MultiplyAddEstimate(v, x[k0], a0);
                    v = ((q >> 8) & 15) - ((low >> 1) & 16); a0 = float.MultiplyAddEstimate(v, x[k0 + 1], a0);
                    v = ((q >> 16) & 15) - ((low >> 2) & 16); a0 = float.MultiplyAddEstimate(v, x[k0 + 2], a0);
                    v = ((q >> 24) & 15) - ((low >> 3) & 16); a0 = float.MultiplyAddEstimate(v, x[k0 + 3], a0);
                    v = ((q >> 4) & 15) - (high & 16); b0 = float.MultiplyAddEstimate(v, x[k0 + 16], b0);
                    v = ((q >> 12) & 15) - ((high >> 1) & 16); b0 = float.MultiplyAddEstimate(v, x[k0 + 17], b0);
                    v = ((q >> 20) & 15) - ((high >> 2) & 16); b0 = float.MultiplyAddEstimate(v, x[k0 + 18], b0);
                    v = ((q >> 28) & 15) - ((high >> 3) & 16); b0 = float.MultiplyAddEstimate(v, x[k0 + 19], b0);
                }
                float d = Scale(both >> (16 * h)); s0 = float.MultiplyAddEstimate(d, a0 + b0, s0);
            }
        }
        output[Grid.IdxX * Rows + row] = s0;
    }
}
