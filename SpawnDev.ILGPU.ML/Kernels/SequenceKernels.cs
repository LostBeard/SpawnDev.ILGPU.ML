using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

using V = ArrayView1D<float, Stride1D.Dense>;

/// <summary>What ONNX's operators for language models need besides attention: rotary positions, linear attention, causal convolution, writing into a cache, products with one matrix a row.</summary>
public class SequenceKernels(Accelerator accelerator) : IDisposable
{
    private Action<Index1D, V, V, V, V, V, Turn>? _rotate;
    private Action<Index1D, V, V, V, V, Recurrence>? _scan;
    private Action<Index1D, V, V, V, Recurrence, int>? _update, _state, _read, _follow;
    private Action<Index1D, V, V, V, Recurrence, int, int, int>? _keep;
    private Action<Index1D, V, V, V, V, V, Causal>? _causal;
    private Action<Index1D, V, V, V, Causal>? _history;
    private Action<Index1D, V, V, V, V, Cache>? _write;
    private Action<Index1D, V, V, V, V, V, Grouped>? _grouped;

    /// <summary>A rotation. Public, as the structures below, because ILGPU's launchers, in an assembly of their own, take it.</summary>
    public struct Turn
    {
        /// <summary>Values of a head, those of them that are turned, positions, elements from one position to the next and from one batch entry to the next.</summary>
        public int Head, Turned, Positions, PositionStride, BatchStride;
        /// <summary>1: neighbours are a pair, 0: a value and the one half the turned values behind it.</summary>
        public int Neighbours;
        /// <summary>Which row of the tables a position has: 0: its own number behind <see cref="FirstRow"/>, in the tables of its batch entry; 1: the one that the numbers give for it; 2: its own number
        /// behind the first of the numbers; 3: that of the last positions of an entry that has numbers[entry] + 1 of them.</summary>
        public int Numbered, FirstRow;
        /// <summary>Batch entries of the position numbers and of the tables without them.</summary>
        public int NumberedBatches, TableBatches;
    }

    /// <summary>Linear attention with a state [batch, value heads, key width, value width].</summary>
    public struct Recurrence
    {
        /// <summary>Tokens; heads of the queries, keys, values and the output; width of a key, of a value.</summary>
        public int Tokens, QueryHeads, KeyHeads, ValueHeads, OutHeads, KeyWidth, ValueWidth;
        /// <summary>Where the keys, values, decays and rates begin in the buffer that starts with the queries.</summary>
        public int Keys, Values, Decays, Rates;
        /// <summary>Decays a value head: 0, 1 or one a key element. Rates a token: 0, 1 or one a value head.</summary>
        public int DecayWidth, RateWidth;
        /// <summary>1: the state after every token is kept as well. 2: what every token added, behind <see cref="Added"/>. 3: both.</summary>
        public int Trail, Added;
        /// <summary>Elements of the state from one key element to the next, and from one value element to the next: the state may be [key, value] or [value, key].</summary>
        public int KeyStep, ValueStep;
        /// <summary>Where the buffer with the queries says at which token each batch entry begins, and behind the last one ends; 0: all have <see cref="Tokens"/>.</summary>
        public int Ranges;
        /// <summary>Where that buffer has the token each token follows, counted in its batch entry, -1 for the state before all, -2 for entries whose tokens follow each other; 0: all do. It needs
        /// <see cref="Trail"/> 1, and the state before the tokens behind <see cref="Before"/> in the trail.</summary>
        public int Parents, Before;
        /// <summary>The factor of the output.</summary>
        public float Scale;
    }

    /// <summary>A causal depthwise convolution.</summary>
    public struct Causal
    {
        /// <summary>Channels, new samples, samples of the history, length and dilation of the filter.</summary>
        public int Channels, Samples, History, Length, Dilation;
        /// <summary>1: there is a past (else it is 0); there is a bias; the result goes through x / (1 + exp(-x)).</summary>
        public int Past, Bias, Silu;
    }

    /// <summary>A cache [batch, before, length, inner] into which every batch entry writes from a place of its own.</summary>
    public struct Cache
    {
        /// <summary>Elements of a batch entry, places, new places, elements behind the axis, 1: the places go round.</summary>
        public int Entry, Length, New, Inner, Round;
        /// <summary>1: the first new place is <see cref="Shift"/> for every batch entry, and the buffer of places is not read; 0: it is what that buffer says, and Shift.</summary>
        public int Same, Shift;
        /// <summary>Places of the past; those behind them are 0 until they are written.</summary>
        public int Past;
    }

    /// <summary>Rows times matrices that they name.</summary>
    public struct Grouped
    {
        /// <summary>Matrices a row names, width of a row, of a result; 1: the matrices are transposed; 1: there is a bias.</summary>
        public int Chosen, Inner, Columns, Transposed, Bias;
    }

    /// <summary>input, every pair of values turned by the angle of its position. <paramref name="numbers"/> is any buffer when the shape says that there are none.</summary>
    internal void Rotate(V input, V cos, V sin, V numbers, V output, int count, Turn s)
    {
        if (count == 0) return;
        (_rotate ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, Turn>(RotateImpl))
            (count, input, cos, sin, numbers, output, s);
    }

    private static void RotateImpl(Index1D i, V input, V cos, V sin, V numbers, V output, Turn s)
    {
        int at = i % s.Head; float x = input[i];
        if (at < s.Turned)
        {
            int half = s.Turned / 2, batch = i / s.BatchStride, position = i / s.PositionStride % s.Positions, pair, other; bool second;
            if (s.Neighbours != 0) { pair = at / 2; second = at % 2 == 1; other = second ? i - 1 : i + 1; }
            else { second = at >= half; pair = second ? at - half : at; other = second ? i - half : i + half; }
            int row;
            if (s.Numbered == 1) row = (int)numbers[batch % s.NumberedBatches * s.Positions + position];
            else if (s.Numbered == 2) row = (int)numbers[0] + position;
            else if (s.Numbered == 3) row = (int)numbers[batch] + 1 - s.Positions + position;
            else row = s.FirstRow + batch % s.TableBatches * s.Positions + position;
            float c = cos[row * half + pair], n = sin[row * half + pair], y = input[other];
            x = second ? n * y + c * x : c * x - n * y;
        }
        output[i] = x;
    }

    /// <summary>
    /// <paramref name="sequence"/> holds the queries [batch, tokens, heads * width], then the keys, values, decays and rates as <paramref name="s"/> says; <paramref name="state"/> goes from the state before
    /// the first token to the one behind the last. <paramref name="trail"/> [batch, tokens, state] is any buffer when it is not asked for.
    /// </summary>
    internal void LinearAttention(V sequence, V state, V output, V trail,
        V update, int batch, Recurrence s)
    {
        if (batch == 0 || s.Tokens == 0) return;
        int columns = checked(batch * s.ValueHeads * s.ValueWidth);
        if (accelerator.AcceleratorType != AcceleratorType.WebGL)
        {
            (_scan ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, Recurrence>(ScanImpl))
                (columns, sequence, state, output, trail, s);
            return;
        }
        // A thread of WebGL cannot write several elements from one place in the program, as the loop over a column does: some launches a token there, each writing one value a thread.
        _update ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Recurrence, int>(UpdateImpl);
        _state ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Recurrence, int>(StateImpl);
        _read ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Recurrence, int>(ReadImpl);
        int size = s.ValueHeads * s.KeyWidth * s.ValueWidth;
        for (int t = 0; t < s.Tokens; t++)
        {
            if (s.Parents != 0) (_follow ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Recurrence, int>(FollowImpl))(batch * size, sequence, trail, state, s, t);
            _update(columns, sequence, state, update, s, t);
            _state(batch * size, sequence, update, state, s, t);
            _read(batch * s.OutHeads * s.ValueWidth, sequence, state, output, s, t);
            if ((s.Trail & 1) != 0) (_keep ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Recurrence, int, int, int>(KeepImpl))(batch * size, sequence, state, trail, s, t, size, 0);
            if ((s.Trail & 2) != 0) (_keep ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Recurrence, int, int, int>(KeepImpl))(columns, sequence, update, trail, s, t, s.ValueHeads * s.ValueWidth, s.Added);
        }
    }

    private static int First(V sequence, Recurrence s, int batch) => s.Ranges == 0 ? batch * s.Tokens : (int)sequence[s.Ranges + batch];

    private static int Length(V sequence, Recurrence s, int batch) => s.Ranges == 0 ? s.Tokens : (int)sequence[s.Ranges + batch + 1] - (int)sequence[s.Ranges + batch];

    /// <summary>Where in the trail the state is that token t of a batch entry starts from; -1: it is the one of the token before it.</summary>
    private static int StartsFrom(V sequence, Recurrence s, int batch, int t, int size)
    {
        if (s.Parents == 0) return -1;
        int first = First(sequence, s, batch), parent = (int)sequence[s.Parents + first + t];
        if ((int)sequence[s.Parents + first] == -2) return -1;
        return parent < 0 ? s.Before + batch * size : (first + parent) * size;
    }

    private static float Decay(V sequence, Recurrence s, int token, int head, int element)
        => s.DecayWidth == 0 ? 1f : MathF.Exp(sequence[s.Decays + (token * s.ValueHeads + head) * s.DecayWidth + (s.DecayWidth == 1 ? 0 : element)]);

    /// <summary>u: what the keys of a token add to a column of the state. <paramref name="token"/> counts over the batch, <paramref name="at"/> is the column's first element.</summary>
    private static float Update(V sequence, V state, Recurrence s, int token, int head, int column, int at)
    {
        float u = sequence[s.Values + (token * s.ValueHeads + head) * s.ValueWidth + column];
        if (s.RateWidth == 0) return u;
        int key = s.Keys + (token * s.KeyHeads + head / (s.ValueHeads / s.KeyHeads)) * s.KeyWidth;
        float known = 0f;
        for (int e = 0; e < s.KeyWidth; e++) known += Decay(sequence, s, token, head, e) * state[at + e * s.KeyStep] * sequence[key + e];
        return sequence[s.Rates + token * s.RateWidth + (s.RateWidth == 1 ? 0 : head)] * (u - known);
    }

    /// <summary>A column of the state of one head, from the first token to the last.</summary>
    private static void ScanImpl(Index1D i, V sequence, V state, V output, V trail, Recurrence s)
    {
        int column = i % s.ValueWidth, head = i / s.ValueWidth, batch = head / s.ValueHeads; head -= batch * s.ValueHeads;
        int size = s.ValueHeads * s.KeyWidth * s.ValueWidth, inState = head * s.KeyWidth * s.ValueWidth + column * s.ValueStep, at = batch * size + inState;
        int perState = s.OutHeads / s.ValueHeads, perQuery = s.OutHeads / s.QueryHeads, keyHead = head / (s.ValueHeads / s.KeyHeads);
        int first = First(sequence, s, batch), length = Length(sequence, s, batch);
        for (int t = 0; t < length; t++)
        {
            int from = StartsFrom(sequence, s, batch, t, size);
            if (from >= 0) for (int e = 0; e < s.KeyWidth; e++) state[at + e * s.KeyStep] = trail[from + inState + e * s.KeyStep];
            int token = first + t, key = s.Keys + (token * s.KeyHeads + keyHead) * s.KeyWidth;
            float u = Update(sequence, state, s, token, head, column, at);
            for (int e = 0; e < s.KeyWidth; e++)
            {
                float now = Decay(sequence, s, token, head, e) * state[at + e * s.KeyStep] + sequence[key + e] * u;
                state[at + e * s.KeyStep] = now;
                if ((s.Trail & 1) != 0) trail[token * size + inState + e * s.KeyStep] = now;
            }
            if ((s.Trail & 2) != 0) trail[s.Added + (token * s.ValueHeads + head) * s.ValueWidth + column] = u;
            for (int r = 0; r < perState; r++)
            {
                int outHead = head * perState + r, query = (token * s.QueryHeads + outHead / perQuery) * s.KeyWidth;
                float sum = 0f;
                for (int e = 0; e < s.KeyWidth; e++) sum += sequence[query + e] * state[at + e * s.KeyStep];
                output[(token * s.OutHeads + outHead) * s.ValueWidth + column] = s.Scale * sum;
            }
        }
    }

    private static void FollowImpl(Index1D i, V sequence, V trail, V state, Recurrence s, int t)
    {
        int size = s.ValueHeads * s.KeyWidth * s.ValueWidth, batch = i / size, from = t < Length(sequence, s, batch) ? StartsFrom(sequence, s, batch, t, size) : -1;
        float value = state[i];
        if (from >= 0) value = trail[from + i - batch * size];
        state[i] = value;
    }

    private static void KeepImpl(Index1D i, V sequence, V from, V trail, Recurrence s, int t, int size, int start)
    {
        int batch = i / size;
        if (t < Length(sequence, s, batch)) trail[start + (First(sequence, s, batch) + t) * size + i - batch * size] = from[i];
    }

    private static void UpdateImpl(Index1D i, V sequence, V state, V update, Recurrence s, int t)
    {
        int column = i % s.ValueWidth, head = i / s.ValueWidth, batch = head / s.ValueHeads; head -= batch * s.ValueHeads;
        float u = 0f;
        if (t < Length(sequence, s, batch)) u = Update(sequence, state, s, First(sequence, s, batch) + t, head, column, (batch * s.ValueHeads + head) * s.KeyWidth * s.ValueWidth + column * s.ValueStep);
        update[i] = u;
    }

    private static void StateImpl(Index1D i, V sequence, V update, V state, Recurrence s, int t)
    {
        int matrix = s.KeyWidth * s.ValueWidth, all = i / matrix, rest = i - all * matrix, batch = all / s.ValueHeads, head = all - batch * s.ValueHeads;
        int column = s.ValueStep == 1 ? rest % s.ValueWidth : rest / s.KeyWidth, element = s.ValueStep == 1 ? rest / s.ValueWidth : rest % s.KeyWidth;
        float value = state[i];
        if (t < Length(sequence, s, batch))
        {
            int token = First(sequence, s, batch) + t;
            value = Decay(sequence, s, token, head, element) * value + sequence[s.Keys + (token * s.KeyHeads + head / (s.ValueHeads / s.KeyHeads)) * s.KeyWidth + element] * update[all * s.ValueWidth + column];
        }
        state[i] = value;
    }

    private static void ReadImpl(Index1D i, V sequence, V state, V output, Recurrence s, int t)
    {
        int column = i % s.ValueWidth, all = i / s.ValueWidth, batch = all / s.OutHeads, outHead = all - batch * s.OutHeads;
        if (t >= Length(sequence, s, batch)) return;
        int token = First(sequence, s, batch) + t, at = (batch * s.ValueHeads + outHead / (s.OutHeads / s.ValueHeads)) * s.KeyWidth * s.ValueWidth + column * s.ValueStep, query = (token * s.QueryHeads + outHead / (s.OutHeads / s.QueryHeads)) * s.KeyWidth;
        float sum = 0f;
        for (int e = 0; e < s.KeyWidth; e++) sum += sequence[query + e] * state[at + e * s.KeyStep];
        output[(token * s.OutHeads + outHead) * s.ValueWidth + column] = s.Scale * sum;
    }

    /// <summary>input [batch, channels, samples] behind its history, filtered with weights [channels, length]. <paramref name="past"/> and <paramref name="bias"/> are any two buffers where there is none.</summary>
    internal void CausalConv(V input, V weights, V bias, V past, V output, int batch, Causal s)
    {
        int count = checked(batch * s.Channels * s.Samples);
        if (count == 0) return;
        (_causal ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, Causal>(CausalImpl))
            (count, input, weights, bias, past, output, s);
    }

    /// <summary>The last samples of history and input together: the next call's history.</summary>
    internal void CausalHistory(V input, V past, V next, int batch, Causal s)
    {
        int count = checked(batch * s.Channels * s.History);
        if (count == 0) return;
        (_history ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Causal>(HistoryImpl))(count, input, past, next, s);
    }

    private static float Sample(V input, V past, Causal s, int row, int at)
    {
        if (at >= s.History) return input[row * s.Samples + at - s.History];
        return s.Past != 0 ? past[row * s.History + at] : 0f;
    }

    private static void CausalImpl(Index1D i, V input, V weights, V bias, V past, V output, Causal s)
    {
        int row = i / s.Samples, at = i - row * s.Samples, channel = row % s.Channels;
        float sum = 0f;
        for (int k = 0; k < s.Length; k++) sum += weights[channel * s.Length + k] * Sample(input, past, s, row, at + k * s.Dilation);
        if (s.Bias != 0) sum += bias[channel];
        output[i] = s.Silu != 0 ? sum / (1f + MathF.Exp(-sum)) : sum;
    }

    private static void HistoryImpl(Index1D i, V input, V past, V next, Causal s)
    {
        int row = i / s.History;
        next[i] = Sample(input, past, s, row, i - row * s.History + s.Samples);
    }

    /// <summary>output = past with <paramref name="update"/> written into it, for each batch entry from its own <paramref name="places"/> on.</summary>
    internal void WriteCache(V past, V update, V places, V output, int count, Cache s)
    {
        if (count == 0) return;
        (_write ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, Cache>(WriteImpl))
            (count, past, update, places, output, s);
    }

    private static void WriteImpl(Index1D i, V past, V update, V places, V output, Cache s)
    {
        int inner = i % s.Inner, rest = i / s.Inner, place = rest % s.Length, before = rest / s.Length, at = place - s.Shift;
        if (s.Same == 0) at -= (int)places[i / s.Entry];
        if (s.Round != 0) { at %= s.Length; if (at < 0) at += s.Length; }
        float value = 0f;
        if (at >= 0 && at < s.New) value = update[(before * s.New + at) * s.Inner + inner];
        else if (place < s.Past) value = past[(before * s.Past + place) * s.Inner + inner];
        output[i] = value;
    }

    /// <summary>output [rows, chosen, columns]: each row of input [rows, inner] times each of the matrices that <paramref name="choice"/> [rows, chosen] names.</summary>
    internal void GroupedProduct(V input, V weights, V choice, V bias, V output, int rows, Grouped s)
    {
        int count = checked(rows * s.Chosen * s.Columns);
        if (count == 0) return;
        (_grouped ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, Grouped>(GroupedImpl))
            (count, input, weights, choice, bias, output, s);
    }

    private static void GroupedImpl(Index1D i, V input, V weights, V choice, V bias, V output, Grouped s)
    {
        int pick = i / s.Columns, column = i - pick * s.Columns, row = pick / s.Chosen * s.Inner, group = (int)choice[pick], matrix = group * s.Inner * s.Columns;
        int at = matrix + (s.Transposed != 0 ? column * s.Inner : column), step = s.Transposed != 0 ? 1 : s.Columns;
        float sum = 0f;
        for (int k = 0; k < s.Inner; k++) sum += input[row + k] * weights[at + k * step];
        if (s.Bias != 0) sum += bias[group * s.Columns + column];
        output[i] = sum;
    }

    /// <summary>Nothing to free: the kernels belong to the accelerator.</summary>
    public void Dispose() { }
}
