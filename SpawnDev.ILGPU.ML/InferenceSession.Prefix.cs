using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;

namespace SpawnDev.ILGPU.ML;

// The beginning of a context in a file (GgufGenerator.SavePrefixAsync): what a session has beside the K/V rows of its cache. The states that describe one cursor are there for a few places only (InferenceSession.KeptStates.cs), so the
// file ends at one of them.
public partial class InferenceSession
{
    private const int StateOfConv = 0, StateOfTrunk = 1, StateOfDrafts = 2, StateLastRow = 3;

    /// <summary>The longest beginning of at most <paramref name="most"/> tokens that can go into a file, its mark (-1: the states as they are now) and whether the draft block has seen all of it. 0: there is none.</summary>
    internal (int Tokens, int Mark, bool Drafts) PrefixToSave(int most)
    {
        bool now = DecodePastLen > 0 && DecodePastLen <= most && StatesAreAt(DecodePastLen), ready = MtpReady && _mtp!.LastRow != null;
        if (!HasCursorStates) return (most, -1, ready && most == DecodePastLen);
        int best = now ? DecodePastLen : 0, mark = -1;
        for (int i = 0; i < KeptStates; i++) if (_marks[i].At > best && _marks[i].At <= most) { best = _marks[i].At; mark = i; }
        return (best, mark, best > 0 && (mark < 0 ? ready : _marks[mark].HasMtp));
    }

    /// <summary>The K/V rows for a file: the trunk's, and with <paramref name="drafts"/> those of the draft block behind them. Null when the session has no such block.</summary>
    internal IPrefixRows? PrefixRows(bool drafts) => !drafts ? _decodeCache : _mtp?.Kv is { } own ? new BothRows(_decodeCache!, own) : null;

    private sealed class BothRows(IPrefixRows a, IPrefixRows b) : IPrefixRows
    {
        private readonly int _first = a.RowBytes.Length;
        public string ValueType => a.ValueType;
        public int[] RowBytes { get; } = a.RowBytes.Concat(b.RowBytes).ToArray();
        public Task ReadAsync(int array, int row, Memory<byte> into) => array < _first ? a.ReadAsync(array, row, into) : b.ReadAsync(array - _first, row, into);
        public void Write(int array, int row, ReadOnlySpan<byte> from) { if (array < _first) a.Write(array, row, from); else b.Write(array - _first, row, from); }
    }

    /// <summary>The states at the place <see cref="PrefixToSave"/> named.</summary>
    internal List<PrefixState> StatesToSave(int tokens, int mark, bool drafts)
    {
        var m = mark < 0 ? null : _marks[mark]; var all = new List<PrefixState>();
        if (_convStateCache != null) foreach (var (layer, rows, width, view) in _convStateCache.ForFile(m?.Conv)) all.Add(new(new[] { StateOfConv, 0, layer, rows, width, 0 }, view));
        if (_recurrentState != null) foreach (var (kind, layer, a, b, c, view) in _recurrentState.ForFile(m?.Recurrent, tokens)) all.Add(new(new[] { StateOfTrunk, kind, layer, a, b, c }, view));
        if (!drafts) return all;
        foreach (var (kind, layer, a, b, c, view) in _mtp!.State!.ForFile(m?.Mtp, tokens)) all.Add(new(new[] { StateOfDrafts, kind, layer, a, b, c }, view));
        var row = (m == null ? _mtp.LastRow : m.MtpRow)!; all.Add(new(new[] { StateLastRow, 0, 0, (int)row.Length, 0, 0 }, row.View));
        return all;
    }

    /// <summary>Where a state of a file goes.</summary>
    internal ArrayView1D<float, Stride1D.Dense> StateFromFile(int[] what)
    {
        switch (what[0])
        {
            case StateOfConv when _convStateCache != null: return _convStateCache.FromFile(what[2], what[3], what[4]);
            case StateOfTrunk when _recurrentState != null: return _recurrentState.FromFile(what[1], what[2], what[3], what[4], what[5]);
            case StateOfDrafts when _mtp?.State != null: return _mtp.State.FromFile(what[1], what[2], what[3], what[4], what[5]);
            case StateLastRow when _mtp != null:
                if (_mtp.LastRow == null || _mtp.LastRow.Length != what[3]) { _mtp.LastRow?.Dispose(); _mtp.LastRow = _accelerator.Allocate1D<float>(what[3]); }
                return _mtp.LastRow.View;
            default: throw new InvalidDataException("the saved prefix has a state this model does not have");
        }
    }

    /// <summary>The rows and states of <paramref name="ids"/> came from a file: the cursor is behind them, and the place is kept for other prompts that begin the same way.</summary>
    internal void CameFromFile(int[] ids, bool drafts)
    {
        int tokens = ids.Length; _registry.PleSource?.Remember(ids); DecodePastLen = tokens; _convStateCache?.MovedTo(tokens); _recurrentState?.MovedTo(tokens);
        if (_mtp != null) { _mtp.Upto = drafts ? tokens : -1; if (drafts) _mtp.State?.MovedTo(tokens); }     // -1: no drafts until the next empty context
        KeepStates(0);
    }
}
