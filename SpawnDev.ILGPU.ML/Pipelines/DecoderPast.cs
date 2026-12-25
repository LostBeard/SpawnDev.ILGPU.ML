using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>
/// Feeds tokens to an ONNX decoder and keeps the keys and values of what it has read, so that a new token costs one position and not the whole text again.
/// </summary>
/// <remarks>
/// The keys and values lie in buffers of a FIXED size. A run gets all their rows, the attention mask hides those not in use, and afterwards the new tokens' rows
/// are copied from the model's <c>present.*</c> to the first free ones. So every token runs one graph with the same shapes; if the past grew by a row a token
/// (what these models were exported for), the session would compile the graph again each time. The first run has no rows yet and gets a single hidden one.
/// Where a model does not allow that (<see cref="InferenceSession.PastLayout.FixedSize"/>), its past grows.
/// </remarks>
internal sealed class DecoderPast : IDisposable
{
    private const int LargestPart = 512;                    // tokens in one run: their logits lie on the device all at once

    private readonly InferenceSession _session;
    private readonly Accelerator _accelerator;
    private readonly InferenceSession.PastLayout _layout;
    private readonly bool _fixed, _merged;
    private readonly Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int> _copyRows;
    private readonly Dictionary<string, MemoryBuffer1D<float, Stride1D.Dense>> _rows = new(), _none = new();
    private Dictionary<string, Tensor> _grown = new();
    private MemoryBuffer1D<float, Stride1D.Dense>? _ids, _mask, _positions;
    private int _room;                                      // rows of the buffers in _rows

    /// <summary>The tokens read so far.</summary>
    public int Length { get; private set; }

    /// <summary>The longest text the model has positions for.</summary>
    public int MaxLength => _layout.MaxPositions;

    /// <summary>Null when the session is no decoder with a past. <paramref name="growing"/>: for tests, let the past grow although it could have a fixed size.</summary>
    public static DecoderPast? For(InferenceSession session, Accelerator accelerator, bool growing = false)
        => session.GetPastLayout() is { } layout ? new DecoderPast(session, accelerator, layout, growing) : null;

    private DecoderPast(InferenceSession session, Accelerator accelerator, InferenceSession.PastLayout layout, bool growing)
    {
        (_session, _accelerator, _layout, _fixed, _merged) = (session, accelerator, layout, layout.FixedSize && !growing, session.BranchInputs.Count > 0);
        _copyRows = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(CopyRowsImpl);
    }

    /// <summary>Forgets what was read and makes room for a text of <paramref name="tokens"/> tokens.</summary>
    public void Begin(int tokens)
    {
        Length = 0; _grown = new();
        foreach (var t in _layout.Tensors)
            if (!_none.ContainsKey(t.Past)) (_none[t.Past] = _accelerator.Allocate1D<float>((long)t.Heads * t.Dim)).MemSetToZero();
        if (!_fixed) return;
        int most = MaxLength - 1, need = Math.Min(tokens, most);                 // a table of the allowed keys ends with the positions: the past and the new token together
        if (_room >= need) { foreach (var b in _rows.Values) b.MemSetToZero(); return; }
        _room = (int)Math.Min(System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(need, 64)), (uint)most);
        foreach (var t in _layout.Tensors)
        {
            if (_rows.Remove(t.Past, out var old)) old.Dispose();
            (_rows[t.Past] = _accelerator.Allocate1D<float>((long)t.Heads * _room * t.Dim)).MemSetToZero();   // hidden rows are read all the same, and times 0 a NaN stays one
        }
    }

    /// <summary>Reads more of the text. Returns the logits behind its last token, valid until the next call.</summary>
    public async Task<ArrayView1D<float, Stride1D.Dense>> ReadAsync(IReadOnlyList<int> tokens)
    {
        if (tokens.Count == 0) throw new ArgumentException("No tokens to read.", nameof(tokens));
        if (_fixed && Length + tokens.Count > _room) throw new InvalidOperationException($"{Length + tokens.Count} tokens do not fit into the {_room} there is room for.");
        for (int at = 0; ;)
        {
            int past = !_fixed ? Length : Length == 0 ? 1 : _room;
            int n = Math.Min(tokens.Count - at, LargestPart), size = n;           // size: a run's shape, so that prompts of similar length share a compiled graph
            if (_fixed)
            {
                int most = Math.Min(LargestPart, MaxLength - past); n = Math.Min(n, most);
                size = n == 1 ? 1 : (int)Math.Min(System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(n, 8)), (uint)most);
            }
            var outputs = await RunAsync(tokens, at, n, size, past).ConfigureAwait(false);
            foreach (var t in _layout.Tensors)
            {
                var present = outputs[t.Present];
                if (present.Shape.Length != 4 || present.Shape[1] != t.Heads || present.Shape[2] != past + size || present.Shape[3] != t.Dim)
                    throw new InvalidOperationException($"'{t.Present}' has the shape [{string.Join(", ", present.Shape)}], not [1, {t.Heads}, {past + size}, {t.Dim}].");
                if (!_fixed) _grown[t.Past] = present;
                else _copyRows(t.Heads * n * t.Dim, present.Data.SubView(0, present.ElementCount), _rows[t.Past].View, n * t.Dim, (past + size) * t.Dim, past * t.Dim, _room * t.Dim, Length * t.Dim);
            }
            Length += n; at += n;
            if (at < tokens.Count) continue;
            var logits = outputs[outputs.ContainsKey("logits") ? "logits" : _session.OutputNames[0]];
            int vocabulary = logits.Shape[^1];
            return logits.Data.SubView((long)(n - 1) * vocabulary, vocabulary);
        }
    }

    private async Task<Dictionary<string, Tensor>> RunAsync(IReadOnlyList<int> tokens, int at, int n, int size, int past)
    {
        var ids = new float[size]; var positions = new float[size]; var mask = new float[past + size];
        for (int i = 0; i < size; i++) { ids[i] = i < n ? tokens[at + i] : 0; positions[i] = Math.Min(Length + i, MaxLength - 1); }
        Array.Fill(mask, 1f, 0, Length); Array.Fill(mask, 1f, past, n);           // the rows in use, and the new tokens (no token sees the filling behind it)
        var inputs = new Dictionary<string, Tensor> { [_layout.Ids] = Input(ref _ids, ids) };
        if (_layout.Mask != null) inputs[_layout.Mask] = Input(ref _mask, mask);
        if (_layout.Positions != null && (_fixed || _layout.PositionRank == 2)) inputs[_layout.Positions] = Input(ref _positions, positions, _layout.PositionRank);
        bool withPast = _fixed || Length > 0 || !_merged;
        if (withPast)
            foreach (var t in _layout.Tensors)
                inputs[t.Past] = !_fixed && _grown.TryGetValue(t.Past, out var grown) ? grown
                    : new Tensor((_fixed && Length > 0 ? _rows : _none)[t.Past].View.SubView(0, (long)t.Heads * past * t.Dim), new[] { 1, t.Heads, past, t.Dim });
        if (_merged) _session.SetInputValue(InferenceSession.UseCacheBranch, withPast);
        return await _session.RunAsync(inputs).ConfigureAwait(false);
    }

    private Tensor Input(ref MemoryBuffer1D<float, Stride1D.Dense>? buffer, float[] values, int rank = 2)
    {
        if (buffer == null || buffer.Length < values.Length) { buffer?.Dispose(); buffer = _accelerator.Allocate1D<float>(System.Numerics.BitOperations.RoundUpToPowerOf2((uint)values.Length)); }
        var view = buffer.View.SubView(0, values.Length); view.CopyFromCPU(values);
        return new Tensor(view, rank == 1 ? new[] { values.Length } : new[] { 1, values.Length });
    }

    // rowsLen values a head, from place fromAt of each of the source's heads to place toAt of the target's
    private static void CopyRowsImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> from, ArrayView1D<float, Stride1D.Dense> to, int rowsLen, int fromHead, int fromAt, int toHead, int toAt)
    {
        int head = i / rowsLen, at = i - head * rowsLen;
        to[head * toHead + toAt + at] = from[head * fromHead + fromAt + at];
    }

    public void Dispose()
    {
        foreach (var b in _rows.Values.Concat(_none.Values)) b.Dispose();
        _rows.Clear(); _none.Clear(); _grown.Clear(); _room = 0;
        _ids?.Dispose(); _mask?.Dispose(); _positions?.Dispose(); _ids = _mask = _positions = null;
    }
}
