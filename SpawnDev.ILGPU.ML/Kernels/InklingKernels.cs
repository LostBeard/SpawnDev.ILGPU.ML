using ILGPU;
using ILGPU.Runtime;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// What Inkling 2 has between its matrix products (rules from llama.cpp's src/models/inkling2.cpp, MIT): short causal convolutions whose taps may depend on the token, attention over the depth of the model, and rows held to a length.
/// Every kernel has one store a thread and no shared memory, so all six backends run the same one.
/// </summary>
public sealed class InklingKernels(Accelerator accelerator) : IDisposable
{
    /// <summary>
    /// The rows a convolution over <paramref name="taps"/> taps keeps between runs. Row p of the sequence lies in row p % rows, so nothing is moved from step to step, a sequence that begins needs no zeros, and a step of up to
    /// <see cref="AgainTokens"/> tokens can run again at the same place, or only its first tokens count: what is read lies in none of the rows it wrote.
    /// </summary>
    public static int RingRows(int taps) => taps + AgainTokens - 1;
    public const int AgainTokens = 9;

    private Action<Index1D, V, V, V, V, V, int, int, int, int, int, float>? _taps;
    private Action<Index1D, V, V, int, int, int, int>? _ring;
    private Action<Index1D, V, V, V, V, int, int, int, int>? _sums;
    private Action<Index1D, V, V, int, int, float>? _scores;
    private Action<Index1D, V, V, V, V, int, int, int, int, int>? _mixed;
    private Action<Index1D, V, V, V, int, int, int, float, int, float, float>? _clip;
    private MemoryBuffer1D<float, Stride1D.Dense>? _none, _nothing;
    private V None => (_none ??= accelerator.Allocate1D(new float[1])).View;
    private V Nothing => (_nothing ??= accelerator.Allocate1D(new float[1])).View;      // a buffer of its own: a launch may miss two inputs

    /// <summary>
    /// output[t, c] = (x[t, c] + sum over lag of (weight[c, taps - 1 - lag] + own[t, head of c, lag]) * x[t - lag, c]) * <paramref name="scale"/>. x is [<paramref name="tokens"/>, <paramref name="channels"/>], its first row stands at
    /// <paramref name="past"/>; <paramref name="ring"/> holds the rows before it (<see cref="KeepRows"/>), and rows before the sequence are zero. <paramref name="own"/>: taps the token brings for each of
    /// <paramref name="heads"/> equal parts of the channels, or null.
    /// </summary>
    public void CausalTaps(V x, V weight, V? own, V? ring, V output, int tokens, int channels, int taps, int heads, int past, float scale)
    {
        if (own.HasValue != heads > 0 || heads > 0 && channels % heads != 0) throw new ArgumentException($"{channels} channels for {heads} heads", nameof(heads));
        (_taps ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, int, int, int, int, int, float>(TapsImpl))
            (tokens * channels, x, weight, own ?? None, ring ?? Nothing, output, channels, taps, heads, RingRows(taps), past, scale);
    }

    private static void TapsImpl(Index1D i, V x, V weight, V own, V ring, V output, int channels, int taps, int heads, int rows, int past, float scale)
    {
        int t = i / channels, c = i % channels; float sum = x[i];
        for (int lag = 0; lag < taps; lag++)
        {
            int row = t - lag, place = past + row; float value = 0f, tap = weight[c * taps + taps - 1 - lag];
            if (row >= 0) value = x[row * channels + c];
            else if (place >= 0) value = ring[place % rows * channels + c];
            if (heads > 0) tap += own[(t * heads + c / (channels / heads)) * taps + lag];
            sum += tap * value;
        }
        output[i] = sum * scale;
    }

    /// <summary>The last rows of x go into the ring, for the run that begins behind them. To be called behind <see cref="CausalTaps"/>, which reads the ring as it was.</summary>
    public void KeepRows(V x, V ring, int tokens, int channels, int taps, int past)
    {
        int rows = RingRows(taps), kept = Math.Min(rows, tokens);
        (_ring ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, int, int, int, int>(RingImpl))(kept * channels, x, ring, channels, rows, past, tokens - kept);
    }

    private static void RingImpl(Index1D i, V x, V ring, int channels, int rows, int past, int first)
    {
        int row = first + i / channels, c = i % channels;
        ring[(past + row) % rows * channels + c] = x[row * channels + c];
    }

    /// <summary>
    /// Attention over the depth: outputs[q][t] = the sum of the states of token t, each brought to a length of one per value, with the weights softmax(state . query q / sqrt(width)). The states are the <paramref name="count"/> rows of
    /// <paramref name="states"/> [count, tokens, width] (null when there are none) and <paramref name="current"/> [tokens, width]; <paramref name="query"/> is [outputs, width]. <paramref name="scratch"/>: <see cref="MixScratch"/> values, <paramref name="parts"/>: <see cref="MixPartValues"/>, in a buffer of their own.
    /// </summary>
    public void DepthMix(V? states, V current, V query, IReadOnlyList<V> outputs, V scratch, V parts, int count, int tokens, int width, float epsilon = 1e-6f)
    {
        int queries = outputs.Count; var all = states ?? None;
        (_sums ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, int, int, int, int>(MixPartsImpl))
            (MixPartValues(count, tokens, queries), all, current, query, parts, width, count, tokens, queries);
        (_scores ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, int, int, float>(MixScoresImpl))
            (MixScratch(count, tokens, queries), parts, scratch, width, queries, epsilon);
        _mixed ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, int, int, int, int, int>(MixedImpl);
        for (int q = 0; q < queries; q++) _mixed(tokens * width, all, current, scratch, outputs[q], width, count, tokens, queries, q);
    }

    /// <summary>Values <see cref="DepthMix"/> needs between its passes.</summary>
    public static int MixScratch(int count, int tokens, int queries) => tokens * (count + 1) * (queries + 1);

    /// <summary>Values of <see cref="DepthMix"/>'s partial sums. A row of the model's width in one thread is a chain of thousands of reads that a GPU waits for: 0.4 ms for one token on an RTX 4070, with nearly nothing to do.</summary>
    public static int MixPartValues(int count, int tokens, int queries) => checked(MixScratch(count, tokens, queries) * MixParts);
    private const int MixParts = 64;

    // [token, state, query, part]: a part of the row times the query; behind the queries, of the row's square
    private static void MixPartsImpl(Index1D i, V states, V current, V query, V parts, int width, int count, int tokens, int queries)
    {
        int part = i % MixParts, of = i / MixParts, q = of % (queries + 1), state = of / (queries + 1) % (count + 1), t = of / (queries + 1) / (count + 1);
        int length = (width + MixParts - 1) / MixParts, from = part * length, to = IntrinsicMath.Min(width, from + length), at = state < count ? (state * tokens + t) * width : t * width; float sum = 0f;
        for (int d = from; d < to; d++)
        {
            float x = state < count ? states[at + d] : current[at + d];
            sum += x * (q < queries ? query[q * width + d] : x);
        }
        parts[i] = sum;
    }

    // [token, state, query]: the score; behind the queries: what brings the state to a length of one per value
    private static void MixScoresImpl(Index1D i, V parts, V scratch, int width, int queries, float epsilon)
    {
        int q = i % (queries + 1), own = i * MixParts, norm = (i - q + queries) * MixParts; float dot = 0f, square = 0f;
        for (int p = 0; p < MixParts; p++) { dot += parts[own + p]; square += parts[norm + p]; }
        float one = 1f / MathF.Sqrt(square / width + epsilon);
        scratch[i] = q < queries ? dot * one / MathF.Sqrt(width) : one;
    }

    private static void MixedImpl(Index1D i, V states, V current, V scratch, V output, int width, int count, int tokens, int queries, int q)
    {
        int t = i / width, d = i % width, at = t * (count + 1) * (queries + 1); float most = scratch[at + q];
        for (int s = 1; s <= count; s++) most = MathF.Max(most, scratch[at + s * (queries + 1) + q]);
        float sum = 0f, mixed = 0f;
        for (int s = 0; s <= count; s++)
        {
            float share = MathF.Exp(scratch[at + s * (queries + 1) + q] - most), x = s < count ? states[(s * tokens + t) * width + d] : current[t * width + d];
            sum += share; mixed += share * scratch[at + s * (queries + 1) + queries] * x;
        }
        output[i] = mixed / sum;
    }

    /// <summary>
    /// Rows of <paramref name="width"/> values, <paramref name="perToken"/> of them for each token, times <paramref name="scale"/> [perToken, width] (null: as they are) and then held to a length of at most <paramref name="longest"/>.
    /// With <paramref name="alpha"/> &gt; 0 they grow behind position <paramref name="floor"/>: times 1 + alpha * ln(max(1, (position + 1) / floor)), the first token standing at <paramref name="past"/>.
    /// </summary>
    public void Clip(V x, V? scale, V output, int rows, int width, int perToken, float longest, int past = 0, float floor = 1f, float alpha = 0f) =>
        (_clip ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, int, int, int, float, int, float, float>(ClipImpl))
            (rows * width, x, scale ?? None, output, width, perToken, scale.HasValue ? 1 : 0, longest, past, floor, alpha);

    private static void ClipImpl(Index1D i, V x, V scale, V output, int width, int perToken, int scaled, float longest, int past, float floor, float alpha)
    {
        int row = i / width, d = i % width, of = row % perToken * width; float square = 0f, own = 0f;
        for (int k = 0; k < width; k++)
        {
            float v = x[row * width + k]; if (scaled != 0) v *= scale[of + k];
            square += v * v; if (k == d) own = v;
        }
        float length = MathF.Sqrt(square), by = length > longest ? longest / length : 1f;
        if (alpha > 0f) by *= 1f + alpha * MathF.Log(MathF.Max(1f, (past + row / perToken + 1f) / floor));
        output[i] = own * by;
    }

    /// <summary>The activation of its experts: beta * tanh(gate / beta) * sigmoid(gate) times linear * tanh(up / linear). Beyond 20 the tangent is 1 in fp32, and some GPUs compute it as infinity over infinity from 88 on.</summary>
    internal static float SituOf(float gate, float up, float beta, float linear) =>
        beta * MathF.Tanh(MathF.Min(20f, MathF.Max(-20f, gate / beta))) / (1f + MathF.Exp(MathF.Min(80f, -gate))) * linear * MathF.Tanh(MathF.Min(20f, MathF.Max(-20f, up / linear)));

    public void Dispose() { _none?.Dispose(); _nothing?.Dispose(); }
}
