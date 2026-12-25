using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

using V = ArrayView1D<float, Stride1D.Dense>;

/// <summary>
/// What recurrent operators for many requests at once need around the recurrence: tokens of requests of different length side by side, trees of guessed tokens, and what each token did to the state, so that
/// the caller can take back the tokens it does not accept. All small numbers (where a request begins, how many tokens to record, which token follows which) stand in one buffer, the plan.
/// </summary>
public class StreamKernels(Accelerator accelerator)
{
    private Action<Index1D, V, V, Part>? _pick;
    private Action<Index1D, V, V, int, int, float>? _length;
    private Action<Index1D, V, V, int, int>? _unit;
    private Action<Index1D, V, V, V, V, Gate>? _gate;
    private Action<Index1D, V, V, V, SequenceKernels.Recurrence, Record>? _fold, _record, _choose;
    private Action<Index1D, V, V, V, SequenceKernels.Recurrence, int, int>? _window;
    private Action<Index1D, V, int, int, int>? _owner;
    private Action<Index1D, V, V, V, V, Stream>? _shift, _state;
    private Action<Index1D, V, V, V, Stream>? _seen;
    private Action<Index1D, V, V, V, V, V, V, Stream>? _filter;
    private Action<Index1D, V, V, V, V, V, Stream, TwoTaps>? _twoTaps;

    /// <summary>A slice of every row, and where it goes.</summary>
    public struct Part
    {
        /// <summary>Its first place in the target, and elements of a row there; elements of a row of the source, the first of them that is taken, and how many.</summary>
        public int Into, IntoRow, Row, Start, Wide;
    }

    internal void Pick(V source, V target, int count, Part s) { if (count > 0) (_pick ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, Part>(PickImpl))(count, source, target, s); }

    private static void PickImpl(Index1D i, V source, V target, Part s) { int row = i / s.Wide; int at = i - row * s.Wide; target[s.Into + row * s.IntoRow + at] = source[row * s.Row + s.Start + at]; }

    /// <summary>Divides every row of <paramref name="wide"/> values from <paramref name="start"/> on by its length.</summary>
    internal void Unit(V x, V lengths, int start, int rows, int wide, float epsilon)
    {
        if (rows == 0) return;
        (_length ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, int, int, float>(LengthImpl))(rows, x, lengths, start, wide, epsilon);
        (_unit ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, int, int>(UnitImpl))(rows * wide, x, lengths, start, wide);
    }

    private static void LengthImpl(Index1D i, V x, V lengths, int start, int wide, float epsilon)
    {
        float sum = 0f; for (int k = 0; k < wide; k++) { float v = x[start + i * wide + k]; sum += v * v; }
        lengths[i] = 1f / MathF.Sqrt(sum + epsilon);
    }

    private static void UnitImpl(Index1D i, V x, V lengths, int start, int wide) => x[start + i] *= lengths[i / wide];

    /// <summary>How fast a head forgets, in log space.</summary>
    public struct Gate
    {
        /// <summary>Where the result goes, heads, decays a head, biases a head.</summary>
        public int Into, Heads, Width, BiasWidth;
        /// <summary>0: -exp(a) * softplus(x + bias), 1: <see cref="Low"/> * sigmoid(exp(a) * (x + bias)).</summary>
        public int Bounded;
        /// <summary>The lowest value.</summary>
        public float Low;
    }

    internal void Gates(V raw, V a, V bias, V target, int count, Gate s) { if (count > 0) (_gate ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, Gate>(GateImpl))(count, raw, a, bias, target, s); }

    private static void GateImpl(Index1D i, V raw, V a, V bias, V target, Gate s)
    {
        int within = i % (s.Heads * s.Width), head = within / s.Width; float factor = MathF.Exp(a[head]), x = raw[i] + bias[s.BiasWidth == 1 ? head : within], g;
        if (s.Bounded != 0) { float y = factor * x, e = MathF.Exp(-MathF.Abs(y)); g = s.Low * (y >= 0f ? 1f / (1f + e) : e / (1f + e)); }
        else { float e = MathF.Exp(-MathF.Abs(x)); g = -factor * (Log1p(e) + (x > 0f ? x : 0f)); }      // ln(1 + exp(x)) without a power that overflows
        target[s.Into + i] = g;
    }

    // ln(1 + e) for 0 <= e <= 1, exact also where 1 + e is 1
    private static float Log1p(float e) { float u = 1f + e, d = u - 1f; return d == 0f ? e : MathF.Log(u) * (e / d); }

    /// <summary>What a call records of its first tokens, and what it takes over from the call before.</summary>
    public struct Record
    {
        /// <summary>Tokens there is room for; elements of a row of the record; decays a head in it.</summary>
        public int Capacity, Row, DecayWidth;
        /// <summary>Where the plan says how many tokens to record, and how many recorded ones to add to the state first, for each batch entry.</summary>
        public int Counts, Pending;
    }

    private static int Limited(int n, int most) => n < 0 ? 0 : n > most ? most : n;

    private static int Length(V plan, SequenceKernels.Recurrence s, int batch) => s.Ranges == 0 ? s.Tokens : (int)plan[s.Ranges + batch + 1] - (int)plan[s.Ranges + batch];

    /// <summary>Adds the recorded tokens that the caller accepted to the state [batch, heads, value, key].</summary>
    internal void Fold(V plan, V record, V state, int count, SequenceKernels.Recurrence s, Record r)
    { if (count > 0) (_fold ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, SequenceKernels.Recurrence, Record>(FoldImpl))(count, plan, record, state, s, r); }

    private static void FoldImpl(Index1D i, V plan, V record, V state, SequenceKernels.Recurrence s, Record r)
    {
        int element = i % s.KeyWidth, rest = i / s.KeyWidth, column = rest % s.ValueWidth, all = rest / s.ValueWidth, batch = all / s.ValueHeads, head = all - batch * s.ValueHeads;
        int count = Limited((int)plan[r.Pending + batch], r.Capacity), decays = batch * r.Row, keys = decays + r.Capacity * s.ValueHeads * r.DecayWidth, added = keys + r.Capacity * s.KeyHeads * s.KeyWidth;
        float value = state[i];
        for (int t = 0; t < count; t++)
            value = value * record[decays + (t * s.ValueHeads + head) * r.DecayWidth + (r.DecayWidth == 1 ? 0 : element)]
                + record[keys + (t * s.KeyHeads + head / (s.ValueHeads / s.KeyHeads)) * s.KeyWidth + element] * record[added + (t * s.ValueHeads + head) * s.ValueWidth + column];
        state[i] = value;
    }

    /// <summary>Decays, keys and what was added, of the first tokens of each batch entry; 0 behind them.</summary>
    internal void Recorded(V plan, V trail, V record, int count, SequenceKernels.Recurrence s, Record r)
    { if (count > 0) (_record ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, SequenceKernels.Recurrence, Record>(RecordImpl))(count, plan, trail, record, s, r); }

    private static void RecordImpl(Index1D i, V plan, V trail, V record, SequenceKernels.Recurrence s, Record r)
    {
        int batch = i / r.Row, at = i - batch * r.Row, first = s.Ranges == 0 ? batch * s.Tokens : (int)plan[s.Ranges + batch], length = Length(plan, s, batch), count = Limited((int)plan[r.Counts + batch], r.Capacity);
        int decays = s.ValueHeads * r.DecayWidth, keys = s.KeyHeads * s.KeyWidth, values = s.ValueHeads * s.ValueWidth; if (count > length) count = length;
        float value = 0f;
        if (at < r.Capacity * decays) { int t = at / decays; if (t < count) value = s.DecayWidth == 0 ? 1f : MathF.Exp(plan[s.Decays + first * decays + at]); }
        else if (at < r.Capacity * (decays + keys)) { at -= r.Capacity * decays; if (at / keys < count) value = plan[s.Keys + first * keys + at]; }
        else { at -= r.Capacity * (decays + keys); if (at / values < count) value = trail[s.Added + first * values + at]; }
        record[i] = value;
    }

    /// <summary>The state before the tokens for every batch entry whose tokens are all recorded: the caller hands back those it accepts.</summary>
    internal void Choose(V plan, V before, V state, int count, SequenceKernels.Recurrence s, Record r)
    { if (count > 0) (_choose ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, SequenceKernels.Recurrence, Record>(ChooseImpl))(count, plan, before, state, s, r); }

    private static void ChooseImpl(Index1D i, V plan, V before, V state, SequenceKernels.Recurrence s, Record r)
    {
        int batch = i / (s.ValueHeads * s.KeyWidth * s.ValueWidth), length = Length(plan, s, batch); float value = state[i];
        if (length > 0 && Limited((int)plan[r.Counts + batch], r.Capacity) == length) value = before[i];
        state[i] = value;
    }

    /// <summary>The states after the last tokens [slots, batch, state], the newest in the last slot and 0 where there was no token.</summary>
    internal void Window(V trail, V state, V output, int slots, int batch, SequenceKernels.Recurrence s)
    { int size = batch * s.ValueHeads * s.KeyWidth * s.ValueWidth; if (size > 0) (_window ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, SequenceKernels.Recurrence, int, int>(WindowImpl))(slots * size, trail, state, output, s, slots, size); }

    private static void WindowImpl(Index1D i, V trail, V state, V output, SequenceKernels.Recurrence s, int slots, int all)
    {
        int slot = i / all, at = i - slot * all, size = s.ValueHeads * s.KeyWidth * s.ValueWidth, batch = at / size, t = s.Tokens - slots + slot; float value = 0f;
        if (slot == slots - 1) value = state[at]; else if (t >= 0) value = trail[(batch * s.Tokens + t) * size + at - batch * size];
        output[i] = value;
    }

    /// <summary>Causal filters over tokens of [tokens, channels], each batch entry behind a history of its own.</summary>
    public struct Stream
    {
        /// <summary>Channels that are filtered, elements of a token, the first channel in it, taps of a filter, tokens between them.</summary>
        public int Channels, Wide, Offset, Taps, Dilation;
        /// <summary>Tokens of a batch entry if all have the same number, batch entries.</summary>
        public int Tokens, Batch;
        /// <summary>Tokens the history reaches back, its channels and the first of ours, 1: it is [length, channels], 0: [channels, length]; 0: there is none and all is 0.</summary>
        public int History, StateChannels, StateOffset, ChannelsLast, Past;
        /// <summary>1: there is a bias; x / (1 + exp(-x)) follows; the token itself is added before <see cref="Scale"/>.</summary>
        public int Bias, Silu, Skip;
        /// <summary>Places in the plan: where the entries begin (0: evenly), the entry of each token, the token before each one (0: the one before it), how many tokens to record, how many recorded ones to
        /// put into the history first.</summary>
        public int Ranges, Owners, Parents, Counts, Pending;
        /// <summary>Tokens there is room for in a record; 1: a batch entry whose tokens are all recorded keeps its history.</summary>
        public int Capacity, Deferred;
        /// <summary>States after the last tokens that are kept (0: only the last one).</summary>
        public int Slots;
        /// <summary>Factor of the sum.</summary>
        public float Scale;
    }

    /// <summary>The batch entry of each token, written into the plan from <paramref name="owners"/> on.</summary>
    internal void Owners(V plan, int ranges, int owners, int tokens, int batch) { if (tokens > 0) (_owner ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, int, int, int>(OwnerImpl))(tokens, plan, ranges, owners, batch); }

    private static void OwnerImpl(Index1D i, V plan, int ranges, int owners, int batch)
    {
        int low = 0, high = batch - 1;      // the last entry that begins at or before the token: empty ones begin where the next does
        while (low < high) { int middle = (low + high + 1) / 2; if ((int)plan[ranges + middle] <= i) low = middle; else high = middle - 1; }
        plan[owners + i] = low;
    }

    private static int First(V plan, Stream s, int batch) => s.Ranges == 0 ? batch * s.Tokens : (int)plan[s.Ranges + batch];

    private static int Count(V plan, Stream s, int batch) => s.Ranges == 0 ? s.Tokens : (int)plan[s.Ranges + batch + 1] - (int)plan[s.Ranges + batch];

    private static bool IsTree(V plan, Stream s, int first, int count) => s.Parents != 0 && count > 0 && (int)plan[s.Parents + first] != -2;

    private static float Old(V history, Stream s, int batch, int channel, int at)
        => s.Past == 0 || at < 0 ? 0f : history[batch * s.StateChannels * s.History + (s.ChannelsLast != 0 ? at * s.StateChannels + s.StateOffset + channel : (s.StateOffset + channel) * s.History + at)];

    /// <summary>output [tokens, channels]. <paramref name="history"/> and <paramref name="bias"/> are any buffers where there is none.</summary>
    internal void Filter(V input, V weights, V bias, V history, V plan, V output, int tokens, Stream s)
    { if (tokens * s.Channels > 0) (_filter ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, V, Stream>(FilterImpl))(tokens * s.Channels, input, weights, bias, history, plan, output, s); }

    private static void FilterImpl(Index1D i, V input, V weights, V bias, V history, V plan, V output, Stream s)
    {
        int token = i / s.Channels, channel = i - token * s.Channels, batch = s.Ranges == 0 ? token / s.Tokens : (int)plan[s.Owners + token], first = First(plan, s, batch), at = token - first, slot = s.History - 1;
        bool tree = IsTree(plan, s, first, Count(plan, s, batch));
        float sum = s.Bias != 0 ? bias[channel] : 0f;
        for (int k = s.Taps - 1; k >= 0; k--)
        {
            float x = at >= 0 ? input[(first + at) * s.Wide + s.Offset + channel] : Old(history, s, batch, channel, slot);
            sum += weights[channel * s.Taps + k] * x;
            if (tree) { for (int d = 0; d < s.Dilation; d++) { if (at >= 0) at = (int)plan[s.Parents + first + at]; else slot--; } }
            else if (at >= s.Dilation) at -= s.Dilation;
            else if (at >= 0) { slot += at + 1 - s.Dilation; at = -1; }
            else slot -= s.Dilation;
        }
        if (s.Skip != 0) sum += input[token * s.Wide + s.Offset + channel];
        sum *= s.Scale;
        output[i] = s.Silu != 0 ? sum / (1f + MathF.Exp(-sum)) : sum;
    }

    /// <summary>Filters of two taps with an addition of their own for each token and group of channels.</summary>
    public struct TwoTaps
    {
        /// <summary>Groups, channels of a group, additions a group and token, the one of the current token; 1: they are [groups, taps].</summary>
        public int Groups, Size, Given, Current, GroupMajor;
        /// <summary>Where the plan has the weights [channels, (before, now)] and what the token before is multiplied with.</summary>
        public int Weights, Mask;
    }

    internal void Filter(V input, V additions, V history, V plan, V output, int tokens, Stream s, TwoTaps f)
    { if (tokens * s.Channels > 0) (_twoTaps ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, V, Stream, TwoTaps>(TwoTapsImpl))(tokens * s.Channels, input, additions, history, plan, output, s, f); }

    private static void TwoTapsImpl(Index1D i, V input, V additions, V history, V plan, V output, Stream s, TwoTaps f)
    {
        int token = i / s.Channels, channel = i - token * s.Channels, batch = (int)plan[s.Owners + token], first = First(plan, s, batch), group = channel / f.Size, row = token * f.Groups * f.Given;
        int now = row + (f.GroupMajor != 0 ? group * f.Given + f.Current : f.Current * f.Groups + group), before = now + (f.GroupMajor != 0 ? 1 : f.Groups);
        float x = input[token * s.Wide + s.Offset + channel], old = token > first ? input[(token - 1) * s.Wide + s.Offset + channel] : Old(history, s, batch, channel, s.History - 1);
        float sum = (plan[f.Weights + channel * 2 + 1] + additions[now]) * x + (plan[f.Weights + channel * 2] + additions[before]) * old * plan[f.Mask + token];
        if (s.Skip != 0) sum += x;
        output[i] = sum * s.Scale;
    }

    /// <summary>The history with recorded tokens [batch, capacity, channels] behind it, as many as the plan says.</summary>
    internal void Shift(V history, V record, V plan, V output, int count, Stream s) { if (count > 0) (_shift ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, Stream>(ShiftImpl))(count, history, record, plan, output, s); }

    private static void ShiftImpl(Index1D i, V history, V record, V plan, V output, Stream s)
    {
        int entry = s.StateChannels * s.History, batch = i / entry, rest = i - batch * entry, channel = rest / s.History, at = rest - channel * s.History + Limited((int)plan[s.Pending + batch], s.Capacity);
        float value; if (at < s.History) value = history[batch * entry + channel * s.History + at]; else value = record[(batch * s.Capacity + at - s.History) * s.StateChannels + channel];
        output[i] = value;
    }

    /// <summary>The history of the next call [(slots,) batch, state]; 0 in channels that are not ours.</summary>
    internal void Next(V input, V history, V plan, V output, int count, Stream s) { if (count > 0) (_state ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, V, Stream>(NextImpl))(count, input, history, plan, output, s); }

    private static void NextImpl(Index1D i, V input, V history, V plan, V output, Stream s)
    {
        int entry = s.StateChannels * s.History, all = entry * s.Batch, slot = i / all, rest = i - slot * all, batch = rest / entry; rest -= batch * entry;
        int channel = (s.ChannelsLast != 0 ? rest % s.StateChannels : rest / s.History) - s.StateOffset, place = s.ChannelsLast != 0 ? rest / s.StateChannels : rest % s.History;
        int first = First(plan, s, batch), count = Count(plan, s, batch), last = s.Slots > 0 ? s.Slots - 1 - slot : 0, at = count - 1 - last, back = s.History - 1 - place, old = s.History - 1;
        float value = 0f;
        if (channel >= 0 && channel < s.Channels && (last == 0 || at >= 0))
        {
            if (s.Deferred != 0 && count > 0 && Limited((int)plan[s.Counts + batch], s.Capacity) == count) at = -1;       // as before the call's tokens
            if (at < 0) { old = place; back = 0; }
            if (IsTree(plan, s, first, count)) { for (int d = 0; d < back; d++) { if (at >= 0) at = (int)plan[s.Parents + first + at]; else old--; } }
            else if (at >= back) at -= back;
            else { old += at + 1 - back; at = -1; }
            value = at >= 0 ? input[(first + at) * s.Wide + s.Offset + channel] : Old(history, s, batch, channel, old);
        }
        output[i] = value;
    }

    /// <summary>The first tokens of each batch entry [batch, capacity, state channels], 0 behind them.</summary>
    internal void Seen(V input, V plan, V output, int count, Stream s) { if (count > 0) (_seen ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, V, V, V, Stream>(SeenImpl))(count, input, plan, output, s); }

    private static void SeenImpl(Index1D i, V input, V plan, V output, Stream s)
    {
        int row = i / s.StateChannels, channel = i - row * s.StateChannels - s.StateOffset, batch = row / s.Capacity, t = row - batch * s.Capacity, count = Count(plan, s, batch), wanted = s.Counts == 0 ? s.Capacity : Limited((int)plan[s.Counts + batch], s.Capacity);
        float value = 0f; if (channel >= 0 && channel < s.Channels && t < count && t < wanted) value = input[(First(plan, s, batch) + t) * s.Wide + s.Offset + channel];
        output[i] = value;
    }
}
