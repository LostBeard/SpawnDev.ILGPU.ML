using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

using V = ArrayView1D<float, Stride1D.Dense>;

/// <summary>
/// The recurrent layers with everything ONNX lets a model choose: activation functions, a limit of what goes into them, coupled gates, texts of different lengths, the batch as first dimension. A step is two launches: the sums of
/// all gates, then what they make of the state. The kernels of <see cref="RecurrentKernels"/> do the usual form in one.
/// </summary>
public class RecurrentOptionKernels(Accelerator accelerator)
{
    /// <summary>One direction of a layer, at one step.</summary>
    public struct Layer
    {
        /// <summary>Texts, hidden values, input values, gates a hidden value has (1 RNN, 3 GRU, 4 LSTM), and how many of them see the last state as it is and are gates in full after the first launch.</summary>
        public int Batch, Hidden, Input, Gates, Fed, Ready;
        /// <summary>Where this step or direction begins in x, W, R, B; the peepholes stand behind B.</summary>
        public int XOff, WOff, ROff, BOff, POff;
        /// <summary>1 where there is a bias, are peepholes; where the forget gate is what the input gate leaves; where a GRU multiplies by its reset gate last.</summary>
        public int HasBias, HasPeephole, Coupled, ResetLast;
        /// <summary>The step, and 1 where each text has a length: behind it the state stays.</summary>
        public int Step, HasLengths;
        /// <summary>The functions of gates, of new values and of what an LSTM hands out, as <see cref="Names"/> counts them.</summary>
        public int F, G, H;
        /// <summary>Their numbers, the limit of what goes into them, and the limit of an LSTM's cell.</summary>
        public float FA, FB, GA, GB, HA, HB, Limit, CellLimit;
    }

    /// <summary>How the steps of a layer stand in its input and output.</summary>
    public struct Order
    {
        /// <summary>Steps, texts, values, directions.</summary>
        public int Time, Batch, Inner, Directions;
        /// <summary>1 where the batch is the first dimension; the first direction that runs backwards; 1 where each text has a length.</summary>
        public int BatchFirst, Backwards, HasLengths;
    }

    /// <summary>The activation functions, with the numbers they take and their defaults.</summary>
    internal static readonly (string Name, int Numbers, float A, float B)[] Names =
    {
        ("sigmoid", 0, 0f, 0f), ("tanh", 0, 0f, 0f), ("relu", 0, 0f, 0f), ("affine", 2, 1f, 0f), ("leakyrelu", 1, .01f, 0f), ("thresholdedrelu", 1, 1f, 0f), ("scaledtanh", 2, 1f, 1f), ("hardsigmoid", 2, .2f, .5f), ("elu", 1, 1f, 0f), ("softsign", 0, 0f, 0f), ("softplus", 0, 0f, 0f),
    };

    private static float Activate(float x, int kind, float a, float b)
    {
        float y = x;
        if (kind == 0) y = 1f / (1f + XMath.Exp(-x));
        else if (kind == 1) y = XMath.Tanh(x);
        else if (kind == 2) y = Math.Max(x, 0f);
        else if (kind == 3) y = a * x + b;
        else if (kind == 4) { if (x < 0f) y = a * x; }
        else if (kind == 5) { if (x < a) y = 0f; }
        else if (kind == 6) y = a * XMath.Tanh(b * x);
        else if (kind == 7) y = Math.Max(0f, Math.Min(1f, a * x + b));
        else if (kind == 8) { if (x < 0f) y = a * (XMath.Exp(x) - 1f); }
        else if (kind == 9) y = x / (1f + Math.Abs(x));
        else y = Math.Max(x, 0f) + XMath.Log(1f + XMath.Exp(-Math.Abs(x)));
        return y;
    }

    /// <summary>sums [batch, gates, hidden] = x W + state R + B, as far as a gate is known without another one.</summary>
    internal void Sums(V x, V w, V r, V b, V state, V sums, Layer s) => (_sums ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, V, Layer>(SumsImpl))(s.Batch * s.Gates * s.Hidden, x, w, r, b, state, sums, s);

    private static void SumsImpl(Index1D i, V x, V w, V r, V b, V state, V sums, Layer s)
    {
        int rows = i / s.Hidden, unit = i - rows * s.Hidden, batch = rows / s.Gates, gate = rows - batch * s.Gates, row = gate * s.Hidden + unit; float sum = 0f;
        if (s.HasBias != 0) { sum = b[s.BOff + row]; if (gate < s.Fed) sum += b[s.BOff + s.Gates * s.Hidden + row]; }
        int from = s.XOff + batch * s.Input, weights = s.WOff + row * s.Input;
        for (int k = 0; k < s.Input; k++) sum = float.MultiplyAddEstimate(x[from + k], w[weights + k], sum);
        if (gate < s.Fed)
        {
            from = batch * s.Hidden; weights = s.ROff + row * s.Hidden;
            for (int k = 0; k < s.Hidden; k++) sum = float.MultiplyAddEstimate(state[from + k], r[weights + k], sum);
        }
        if (gate < s.Ready) sum = Activate(Math.Max(-s.Limit, Math.Min(s.Limit, sum)), s.F, s.FA, s.FB);
        sums[i] = sum;
    }

    /// <summary>The next state of an RNN, or [hidden | cell] of an LSTM (gates i, o, f, c).</summary>
    internal void Next(V sums, V state, V b, V lengths, V next, Layer s)
    {
        if (s.Gates == 1) (_plain ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, Layer>(PlainImpl))(s.Batch * s.Hidden, sums, state, lengths, next, s);
        else (_cell ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, Layer>(CellImpl))(s.Batch * s.Hidden, sums, state, b, lengths, next, s);
    }

    private static void PlainImpl(Index1D i, V sums, V state, V lengths, V next, Layer s)
    {
        bool runs = true; if (s.HasLengths != 0) runs = s.Step < (int)lengths[i / s.Hidden];
        float y; if (runs) y = sums[i]; else y = state[i];
        next[i] = y;
    }

    private static void CellImpl(Index1D i, V sums, V state, V b, V lengths, V next, Layer s)
    {
        int batch = i / s.Hidden, unit = i - batch * s.Hidden, at = batch * s.Gates * s.Hidden + unit, cells = s.Batch * s.Hidden; float cell = state[cells + i], hidden = state[i]; bool runs = true;
        if (s.HasLengths != 0) runs = s.Step < (int)lengths[batch];
        if (runs)
        {
            float a = sums[at], o = sums[at + s.Hidden], f = sums[at + 2 * s.Hidden], c = sums[at + 3 * s.Hidden];
            if (s.HasPeephole != 0) { a += b[s.POff + unit] * cell; f += b[s.POff + 2 * s.Hidden + unit] * cell; }
            a = Activate(Math.Max(-s.Limit, Math.Min(s.Limit, a)), s.F, s.FA, s.FB);
            if (s.Coupled != 0) f = 1f - a; else f = Activate(Math.Max(-s.Limit, Math.Min(s.Limit, f)), s.F, s.FA, s.FB);
            cell = f * cell + a * Activate(Math.Max(-s.Limit, Math.Min(s.Limit, c)), s.G, s.GA, s.GB);
            cell = Math.Max(-s.CellLimit, Math.Min(s.CellLimit, cell));
            if (s.HasPeephole != 0) o += b[s.POff + s.Hidden + unit] * cell;
            hidden = Activate(Math.Max(-s.Limit, Math.Min(s.Limit, o)), s.F, s.FA, s.FB) * Activate(cell, s.H, s.HA, s.HB);
        }
        next[cells + i] = cell; next[i] = hidden;
    }

    /// <summary>The next state of a GRU (gates z, r, h).</summary>
    internal void NextGru(V sums, V r, V b, V lengths, V state, V next, Layer s) => (_gru ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, V, Layer>(GruImpl))(s.Batch * s.Hidden, sums, r, b, lengths, state, next, s);

    private static void GruImpl(Index1D i, V sums, V r, V b, V lengths, V state, V next, Layer s)
    {
        int batch = i / s.Hidden, unit = i - batch * s.Hidden, at = batch * 3 * s.Hidden, row = 2 * s.Hidden + unit, weights = s.ROff + row * s.Hidden, from = batch * s.Hidden; float y = state[i]; bool runs = true;
        if (s.HasLengths != 0) runs = s.Step < (int)lengths[batch];
        if (runs)
        {
            float sum = 0f, keep = sums[at + unit]; if (s.HasBias != 0) sum = b[s.BOff + 3 * s.Hidden + row];
            for (int k = 0; k < s.Hidden; k++) { float h = state[from + k]; if (s.ResetLast == 0) h *= sums[at + s.Hidden + k]; sum = float.MultiplyAddEstimate(h, r[weights + k], sum); }
            if (s.ResetLast != 0) sum *= sums[at + s.Hidden + unit];
            sum += sums[at + row]; y = (1f - keep) * Activate(Math.Max(-s.Limit, Math.Min(s.Limit, sum)), s.G, s.GA, s.GB) + keep * y;
        }
        next[i] = y;
    }

    /// <summary>rows [time, batch, inner]: the input of one direction in the order of its steps; a text that runs backwards begins with its last word.</summary>
    internal void Ordered(V x, V lengths, V rows, Order s) => (_ordered ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Order>(OrderedImpl))(s.Time * s.Batch * s.Inner, x, lengths, rows, s);

    private static void OrderedImpl(Index1D i, V x, V lengths, V rows, Order s)
    {
        int row = i / s.Inner, inner = i - row * s.Inner, step = row / s.Batch, batch = row - step * s.Batch, ends = s.Time; if (s.HasLengths != 0) ends = (int)lengths[batch];
        if (s.Backwards == 0 && step < ends) step = ends - 1 - step;
        int at = step * s.Batch + batch; if (s.BatchFirst != 0) at = batch * s.Time + step;
        rows[i] = x[at * s.Inner + inner];
    }

    /// <summary>y [time, directions, batch, inner] or [batch, time, directions, inner] from steps [directions, time, batch, inner]; 0 behind the end of a text.</summary>
    internal void Placed(V steps, V lengths, V y, Order s) => (_placed ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Order>(PlacedImpl))(s.Time * s.Directions * s.Batch * s.Inner, steps, lengths, y, s);

    private static void PlacedImpl(Index1D i, V steps, V lengths, V y, Order s)
    {
        int row = i / s.Inner, inner = i - row * s.Inner, time, direction, batch;
        if (s.BatchFirst != 0) { direction = row % s.Directions; row /= s.Directions; time = row % s.Time; batch = row / s.Time; }
        else { batch = row % s.Batch; row /= s.Batch; direction = row % s.Directions; time = row / s.Directions; }
        int ends = s.Time; if (s.HasLengths != 0) ends = (int)lengths[batch];
        float value = 0f;
        if (time < ends) { if (direction >= s.Backwards) time = ends - 1 - time; value = steps[((direction * s.Time + time) * s.Batch + batch) * s.Inner + inner]; }
        y[i] = value;
    }

    /// <summary>last [directions, batch, inner] or [batch, directions, inner] from ends [directions, batch, inner]; 0 for a text without words.</summary>
    internal void Last(V ends, V lengths, V last, Order s) => (_last ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Order>(LastImpl))(s.Directions * s.Batch * s.Inner, ends, lengths, last, s);

    private static void LastImpl(Index1D i, V ends, V lengths, V last, Order s)
    {
        int row = i / s.Inner, inner = i - row * s.Inner, direction = row / s.Batch, batch = row - direction * s.Batch; if (s.BatchFirst != 0) { batch = row / s.Directions; direction = row - batch * s.Directions; }
        float value = 0f; bool words = true; if (s.HasLengths != 0) words = (int)lengths[batch] > 0;
        if (words) value = ends[(direction * s.Batch + batch) * s.Inner + inner];
        last[i] = value;
    }

    /// <summary>scores [batch, steps] = v tanh(keys + query) of Bahdanau's attention; far below all others behind the end of a memory.</summary>
    internal void Additive(V keys, V query, V v, V lengths, V scores, int count, int steps, int width, bool hasLengths)
        => (_additive ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, int, int, int>(AdditiveImpl))(count, keys, query, v, lengths, scores, steps, width, hasLengths ? 1 : 0);

    private static void AdditiveImpl(Index1D i, V keys, V query, V v, V lengths, V scores, int steps, int width, int hasLengths)
    {
        int batch = i / steps, step = i - batch * steps; float sum = 0f; bool there = true; if (hasLengths != 0) there = step < (int)lengths[batch];
        if (there) for (int k = 0; k < width; k++) sum += v[k] * XMath.Tanh(keys[i * width + k] + query[batch * width + k]); else sum = -1e30f;
        scores[i] = sum;
    }

    private Action<Index1D, V, V, V, V, V, V, Layer>? _sums, _gru;
    private Action<Index1D, V, V, V, V, Layer>? _plain;
    private Action<Index1D, V, V, V, V, V, Layer>? _cell;
    private Action<Index1D, V, V, V, Order>? _ordered, _placed, _last;
    private Action<Index1D, V, V, V, V, V, int, int, int>? _additive;
}
