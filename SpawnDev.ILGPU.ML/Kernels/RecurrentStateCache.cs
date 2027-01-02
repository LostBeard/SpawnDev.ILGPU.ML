using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Per-step device state for incremental KV-decode of the recurrent mixers that are not attention: the Gated
/// DeltaNet blocks of Qwen3-Next / Qwen4 (the delta-rule scan state [v_heads, head_dim, head_dim] plus the last
/// K-1 rows of the conv input) and Qwen4's PLE block (the last (K-1)*dilation rows of its conv input). The
/// recurrent analogue of <see cref="ShortConvStateCache"/>, and held to the same three contracts (CLAUDE.md,
/// "Per-step STATEFUL caches"):
/// <list type="number">
/// <item>STABLE BINDINGS: a history is staged into a fixed Scratch buffer and committed back into the SAME Active
/// buffer; the scan state is one buffer the scan kernel updates in place. Nothing is ever swapped.</item>
/// <item>NOT idempotent per cursor (a shift register and an accumulated state): callers that run one cursor more
/// than once use <see cref="CreateSnapshot"/> / <see cref="RestoreSnapshot"/>.</item>
/// <item>POSITIONAL IDENTITY: <see cref="StatePos"/> is the only cursor the state describes; a KV-prefix reuse at
/// any other position must fall back to a full prefill.</item>
/// </list>
/// Histories are keyed by (layer, slot): slot 0 = a Gated DeltaNet block's conv input, slot 1 = a PLE conv input, slot 2 = the summed inputs of a sparse-attention block that is not complete yet,
/// slots 4 to 7 = the inputs of a block's four short convolutions (Inkling 2).
/// </summary>
public sealed class RecurrentStateCache : IDisposable
{
    public const int SlotGdnConv = 0, SlotPleConv = 1, SlotBlockInput = 2, SlotTaps = 4;

    private readonly Accelerator _accelerator;

    private sealed class Hist
    {
        public int Rows, Width;
        public MemoryBuffer1D<float, Stride1D.Dense> Active = null!;    // the previous Rows rows, oldest first
        public MemoryBuffer1D<float, Stride1D.Dense> Scratch = null!;   // staging for the update
    }

    private readonly Dictionary<(int Layer, int Slot), Hist> _hist = new();
    private readonly Dictionary<int, MemoryBuffer1D<float, Stride1D.Dense>> _scan = new();

    private readonly Dictionary<int, MemoryBuffer1D<float, Stride1D.Dense>> _blockKeys = new();
    private readonly Dictionary<int, (int Ratio, int Width)> _blockShape = new();
    private readonly List<MemoryBuffer1D<float, Stride1D.Dense>> _retired = new();   // outgrown block keys: freed with the cache, never while it is in use

    public RecurrentStateCache(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>The longest context the state is for: what <see cref="BlockKeys"/> has room for. The session sets it to the K/V cache's length.</summary>
    public int MaxPositions { get; set; } = 2048;

    /// <summary>Number of buffers holding state (0 = the model has no such block).</summary>
    public int NumStates => _hist.Count + _scan.Count;

    /// <summary>The absolute position the state describes: what a step at cursor pastLen == StatePos needs.</summary>
    public int StatePos { get; private set; }

    /// <summary>The live history of (layer, slot): [rows, width], oldest first. Zero for a fresh sequence: the
    /// caller zeroes it (in dispatch order) when its cursor is 0.</summary>
    public ArrayView1D<float, Stride1D.Dense> History(int layer, int slot, int rows, int width)
    {
        _used.Add((layer, slot));
        if (_hist.TryGetValue((layer, slot), out var h))
        {
            if (h.Rows == rows && h.Width == width) return h.Active.View;
            h.Active.Dispose(); h.Scratch.Dispose(); _hist.Remove((layer, slot));
        }
        long n = Math.Max(1L, (long)rows * width);
        h = new Hist { Rows = rows, Width = width, Active = _accelerator.Allocate1D<float>(n), Scratch = _accelerator.Allocate1D<float>(n) };
        h.Active.MemSetToZero(); h.Scratch.MemSetToZero();
        _hist[(layer, slot)] = h;
        return h.Active.View;
    }

    /// <summary>Called BEFORE a kernel that reads the history of (layer, slot) and moves it on by these rows itself: what <see cref="Push"/> does besides its copies.</summary>
    internal void Moves(int layer, int slot, ArrayView1D<float, Stride1D.Dense> x, int seq, int pastLen)
    {
        StatePos = pastLen + seq; if (!_hist.TryGetValue((layer, slot), out var h) || h.Rows <= 0) return;
        Keep(layer, slot, h.Active.View, seq, (rows, inputs) => Push(layer, slot, inputs[0], rows, pastLen), (x, h.Width));
    }

    /// <summary>Advance the history of (layer, slot) by this step's rows x [seq, width]: it becomes the last Rows
    /// rows of [history ++ x]. Call AFTER the dispatch that reads the history (the copies are ordered behind it).
    /// Sets <see cref="StatePos"/> to pastLen + seq.</summary>
    public void Push(int layer, int slot, ArrayView1D<float, Stride1D.Dense> x, int seq, int pastLen)
    {
        StatePos = pastLen + seq;
        if (!_hist.TryGetValue((layer, slot), out var h) || h.Rows <= 0) return;
        Keep(layer, slot, h.Active.View, seq, (rows, inputs) => Push(layer, slot, inputs[0], rows, pastLen), (x, h.Width));
        long w = h.Width, all = h.Rows * w, add = seq * w;
        if (seq >= h.Rows) { h.Active.View.CopyFrom(x.SubView(add - all, all)); return; }
        // Shift the kept rows down through Scratch (a buffer cannot be copied onto itself), then append x. FIXED bindings,
        // never a swap: a captured WebGPU decode plan re-executes these copies with the bindings it recorded.
        long keep = all - add;
        h.Scratch.View.SubView(0, keep).CopyFrom(h.Active.View.SubView(add, keep));
        h.Active.View.SubView(0, keep).CopyFrom(h.Scratch.View.SubView(0, keep));
        h.Active.View.SubView(keep, add).CopyFrom(x.SubView(0, add));
    }

    /// <summary>The history of (layer, slot) for <see cref="InklingKernels.CausalTaps"/>: every row in the place its position gives it, so a step of a few tokens can run again at the same cursor or be taken back without a copy.</summary>
    internal void KeepRows(InklingKernels kernels, int layer, int slot, ArrayView1D<float, Stride1D.Dense> x, int seq, int taps, int pastLen)
    {
        StatePos = pastLen + seq; var h = _hist[(layer, slot)];
        if (seq > InklingKernels.AgainTokens) Keep(layer, slot, h.Active.View, seq, (rows, inputs) => KeepRows(kernels, layer, slot, inputs[0], rows, taps, pastLen), (x, h.Width));
        kernels.KeepRows(x, h.Active.View, seq, h.Width, taps, pastLen);
    }

    // ---- a step of a few tokens of which only the first may count (speculative decoding) ----
    private sealed class Kept
    {
        public MemoryBuffer1D<float, Stride1D.Dense>? Before;
        public MemoryBuffer1D<float, Stride1D.Dense>?[] Inputs = Array.Empty<MemoryBuffer1D<float, Stride1D.Dense>?>();   // a buffer each: WebGPU binds no buffer twice in one kernel
        public ArrayView1D<float, Stride1D.Dense> State;
        public ArrayView1D<float, Stride1D.Dense>[] Rows = Array.Empty<ArrayView1D<float, Stride1D.Dense>>();
        public Action<int, ArrayView1D<float, Stride1D.Dense>[]> Replay = null!;
    }
    private readonly Dictionary<(int Layer, int Slot), Kept> _kept = new();
    private readonly List<(int Layer, int Slot)> _keptNow = new();
    private int _keepSeq;
    internal const int SlotScan = 3;

    /// <summary>The next run may be taken back in part: every state it changes keeps what it was and the rows it changes with, until <see cref="TakeBack"/> or the next call.</summary>
    internal void KeepNextStep(int seq) { _keepSeq = seq; _keptNow.Clear(); }

    /// <summary>
    /// Called before a state is changed by <paramref name="seq"/> rows: copies the state and the rows (<paramref name="inputs"/>: rows x width) when the step is one to keep. <paramref name="replay"/> changes the
    /// state by the first n of the copied rows, the way the step does with all of them.
    /// </summary>
    internal void Keep(int layer, int slot, ArrayView1D<float, Stride1D.Dense> state, int seq, Action<int, ArrayView1D<float, Stride1D.Dense>[]> replay, params (ArrayView1D<float, Stride1D.Dense> Rows, long Width)[] inputs)
    {
        if (_keepSeq != seq) return;
        if (!_kept.TryGetValue((layer, slot), out var k)) _kept[(layer, slot)] = k = new Kept();
        // outgrown buffers are retired: a replay of the round before may still be queued on them
        if (k.Before == null || k.Before.Length < state.Length) { if (k.Before != null) _retired.Add(k.Before); k.Before = _accelerator.Allocate1D<float>(state.Length); }
        if (k.Inputs.Length != inputs.Length) k.Inputs = new MemoryBuffer1D<float, Stride1D.Dense>?[inputs.Length];
        k.Before.View.SubView(0, state.Length).CopyFrom(state);
        k.State = state; k.Replay = replay; k.Rows = new ArrayView1D<float, Stride1D.Dense>[inputs.Length];
        for (int i = 0; i < inputs.Length; i++)
        {
            long n = seq * inputs[i].Width;
            if (k.Inputs[i] is not { } b || b.Length < n) { if (k.Inputs[i] is { } old) _retired.Add(old); k.Inputs[i] = b = _accelerator.Allocate1D<float>(n); }
            k.Rows[i] = b.View.SubView(0, n); k.Rows[i].CopyFrom(inputs[i].Rows.SubView(0, n));
        }
        _keptNow.Add((layer, slot));
    }

    /// <summary>The state after only the first <paramref name="rows"/> tokens of the step that <see cref="KeepNextStep"/> announced, which began at <paramref name="pastLen"/>.</summary>
    internal void TakeBack(int rows, int pastLen)
    {
        int seq = _keepSeq; _keepSeq = 0;      // the replays below are not steps to keep
        if (rows < 0 || rows > seq || StatePos != pastLen + seq) throw new InvalidOperationException($"{rows} tokens of a step of {seq} at {pastLen}: the state is at {StatePos}.");
        if (rows < seq)
            foreach (var key in _keptNow)
            {
                var k = _kept[key];
                k.State.CopyFrom(k.Before!.View.SubView(0, k.State.Length));
                if (rows > 0) k.Replay(rows, k.Rows);
            }
        _keptNow.Clear(); StatePos = pastLen + rows;
    }

    /// <summary>The persistent scan state of a Gated DeltaNet block (updated in place by the scan kernel).</summary>
    public ArrayView1D<float, Stride1D.Dense> ScanState(int layer, int elems)
    {
        _used.Add((layer, SlotScan));
        if (_scan.TryGetValue(layer, out var b))
        {
            if (b.Length == elems) return b.View;
            b.Dispose(); _scan.Remove(layer);
        }
        b = _accelerator.Allocate1D<float>(elems);
        b.MemSetToZero();
        _scan[layer] = b;
        return b.View;
    }

    /// <summary>The keys of the finished blocks of a sparse-attention layer, for MaxPositions / ratio blocks, as <see cref="SparseAttentionKernels.Store"/> lays them out. Like the K/V rows they are addressed by position:
    /// a run from an earlier cursor writes over what came after it, so snapshots do not hold them.</summary>
    public ArrayView1D<float, Stride1D.Dense> BlockKeys(int layer, int ratio, int width)
    {
        _blockShape[layer] = (ratio, width);
        long n = SparseAttentionKernels.StoreLength(Math.Max(1, (MaxPositions + ratio - 1) / ratio), width);      // rounded up: a recorded step makes the key of an unfinished block too
        if (_blockKeys.TryGetValue(layer, out var b))
        {
            if (b.Length >= n) return b.View;                                               // the length follows the K/V cache's, which a session may change between chats
            _retired.Add(b);                                                                // work of the sequence before may still be queued on it
        }
        return (_blockKeys[layer] = _accelerator.Allocate1D<float>(n)).View;
    }

    /// <summary>What the stores of all sparse-attention layers hold for their blocks 0 to 31, <paramref name="width"/> values a key (tests).</summary>
    internal async Task<float[]> FirstBlockKeysAsync(int width)
    {
        var all = new List<float>();
        foreach (var layer in _blockKeys.Keys.Order()) all.AddRange(await _blockKeys[layer].View.SubView(0, SparseAttentionKernels.StoreLength(1, width)).CopyToHostAsync().ConfigureAwait(false));
        return all.ToArray();
    }

    /// <summary>Record the cursor the state now describes (a block without a history still advances it).</summary>
    public void Advance(int pastLen, int seq) => StatePos = pastLen + seq;

    /// <summary>The state went on to <paramref name="position"/> without an operator having run: a recorded command plan ran the step (<see cref="WebGPUDecodeCapture"/>).</summary>
    internal void MovedTo(int position) => StatePos = position;

    /// <summary>Whether the step of the token at <paramref name="at"/> can do the work of every later one, so that one recorded step can stand for them. A sparse-attention block closes a block of keys every few tokens only; recorded, it
    /// makes the unfinished block's key at every token (<see cref="Operators.BlockSelectOperator.EveryStepAlike"/>). Its position is its first token's: known without a table as soon as the block begins behind the last of
    /// <paramref name="pictures"/>, a few tokens after it. (Until 2026-12-29 no step was recorded with a picture in the context: Qwen4 in a browser wrote 1.7 tokens a second then instead of 3.8, measured by Lore.)</summary>
    internal bool StepIsAlike(ContextPictures? pictures, int at)
        => pictures is not { Pictures.Count: > 0 } || _blockKeys.Count == 0 || _blockShape.Values.All(s => pictures.BlockShift(at, s.Ratio) != null);

    // The context lengths from which sparse-attention blocks choose among their key blocks: a step then has more work than one before (layers may differ).
    private readonly SortedSet<int> _choosesFrom = new();
    internal void ChoosesFrom(int positions) => _choosesFrom.Add(positions);
    /// <summary>The same number for two context lengths whose steps have the same work. A recorded step holds for one of them.</summary>
    internal int WorkAt(int positions) => _choosesFrom.Count(from => positions >= from);

    /// <summary>A step failed half way: the state describes no cursor any more, so nothing can continue from it until <see cref="Reset"/>.</summary>
    internal void Invalidate() => StatePos = -1;

    /// <summary>A device-side copy of every state buffer and the cursor they describe.</summary>
    public sealed class Snapshot : IDisposable
    {
        internal readonly Dictionary<(int, int), MemoryBuffer1D<float, Stride1D.Dense>> Hist = new();
        internal readonly Dictionary<int, MemoryBuffer1D<float, Stride1D.Dense>> Scan = new();
        internal int StatePos;
        public void Dispose()
        {
            foreach (var b in Hist.Values) b.Dispose();
            foreach (var b in Scan.Values) b.Dispose();
            Hist.Clear(); Scan.Clear();
        }
    }

    /// <summary>For a file (<see cref="Pipelines.PrefixFile"/>): every state as it is now or as <paramref name="kept"/> has it, and the block keys of the first <paramref name="positions"/> tokens. <see cref="FromFile"/> takes the same numbers.</summary>
    internal IEnumerable<(int Kind, int Layer, int A, int B, int C, ArrayView1D<float, Stride1D.Dense> View)> ForFile(Snapshot? kept, int positions)
    {
        var all = new List<(int, int, int, int, int, ArrayView1D<float, Stride1D.Dense>)>();
        foreach (var (k, h) in _hist.OrderBy(h => h.Key)) all.Add((0, k.Layer, k.Slot, h.Rows, h.Width, kept == null ? h.Active.View : kept.Hist[k].View));
        foreach (var (layer, b) in _scan.OrderBy(b => b.Key)) all.Add((1, layer, (int)b.Length, 0, 0, kept == null ? b.View : kept.Scan[layer].View));
        foreach (var (layer, b) in _blockKeys.OrderBy(b => b.Key)) { var (ratio, width) = _blockShape[layer]; all.Add((2, layer, ratio, width, positions, b.View.SubView(0, KeysOf(positions, ratio, width)))); }
        return all;
    }
    internal ArrayView1D<float, Stride1D.Dense> FromFile(int kind, int layer, int a, int b, int c) => kind switch
    {
        0 => History(layer, a, b, c),
        1 => ScanState(layer, a),
        2 => BlockKeys(layer, a, b).SubView(0, KeysOf(c, a, b)),
        _ => throw new InvalidDataException($"a state of kind {kind}"),
    };
    private static long KeysOf(int positions, int ratio, int width) => SparseAttentionKernels.StoreLength((positions + ratio - 1) / ratio, width);

    public Snapshot CreateSnapshot()
    {
        var s = new Snapshot { StatePos = StatePos };
        foreach (var (k, h) in _hist) { var b = _accelerator.Allocate1D<float>(h.Active.Length); b.View.CopyFrom(h.Active.View); s.Hist[k] = b; }
        foreach (var (k, st) in _scan) { var b = _accelerator.Allocate1D<float>(st.Length); b.View.CopyFrom(st.View); s.Scan[k] = b; }
        return s;
    }

    /// <summary><see cref="CreateSnapshot"/> into the buffers of an earlier one, for a state that is saved again and again (a round of drafts).</summary>
    internal void Save(ref Snapshot? into)
    {
        var s = into;
        if (s == null || _hist.Any(h => !s.Hist.TryGetValue(h.Key, out var b) || b.Length != h.Value.Active.Length) || _scan.Any(c => !s.Scan.TryGetValue(c.Key, out var b) || b.Length != c.Value.Length))
        {
            s?.Dispose(); into = CreateSnapshot();
            return;
        }
        foreach (var (k, h) in _hist) s.Hist[k].View.CopyFrom(h.Active.View);
        foreach (var (k, st) in _scan) s.Scan[k].View.CopyFrom(st.View);
        s.StatePos = StatePos;
    }

    // Parts of a prompt that pass the blocks together (InferenceSession.RunPartsTogetherAsync): no moment exists when every block's state is at the end of one of them, so each state is copied when that part has passed
    // its operator. By state, not by layer: a layer's operators can lie on both sides of a pause (the n-gram embeddings of Qwen4), and the next part has moved the first one's state on by then.
    private readonly HashSet<(int Layer, int Slot)> _used = new();
    /// <summary>A part goes on: <see cref="SaveUsed"/> copies the states that are used from here on.</summary>
    internal void BeginUsed() => _used.Clear();
    /// <summary>Copies the states used since <see cref="BeginUsed"/>, which are those at <paramref name="position"/> now. After a part's last block the snapshot is what <see cref="Save"/> would have given there.</summary>
    internal void SaveUsed(ref Snapshot? into, int position)
    {
        var s = into ??= new Snapshot(); s.StatePos = position;
        foreach (var (k, h) in _hist) if (_used.Contains(k)) Copy(s.Hist, k, h.Active);
        foreach (var (k, st) in _scan) if (_used.Contains((k, SlotScan))) Copy(s.Scan, k, st);
        void Copy<TKey>(Dictionary<TKey, MemoryBuffer1D<float, Stride1D.Dense>> to, TKey key, MemoryBuffer1D<float, Stride1D.Dense> from) where TKey : notnull
        {
            if (!to.TryGetValue(key, out var b) || b.Length != from.Length) { b?.Dispose(); to[key] = b = _accelerator.Allocate1D<float>(from.Length); }
            b.View.CopyFrom(from.View);
        }
    }

    public void RestoreSnapshot(Snapshot s)
    {
        foreach (var (k, b) in s.Hist) if (_hist.TryGetValue(k, out var h)) h.Active.View.CopyFrom(b.View);
        foreach (var (k, b) in s.Scan) if (_scan.TryGetValue(k, out var st)) st.View.CopyFrom(b.View);
        StatePos = s.StatePos;
    }

    /// <summary>Start a fresh sequence. ZEROES the buffers, never disposes them: this runs from sync paths where a
    /// dispatch of the previous generation may still read them.</summary>
    public void Reset()
    {
        foreach (var h in _hist.Values) { h.Active.MemSetToZero(); h.Scratch.MemSetToZero(); }
        foreach (var b in _scan.Values) b.MemSetToZero();
        StatePos = 0;
    }

    public void Dispose()
    {
        foreach (var h in _hist.Values) { h.Active.Dispose(); h.Scratch.Dispose(); }
        foreach (var b in _scan.Values) b.Dispose();
        foreach (var b in _blockKeys.Values) b.Dispose();
        foreach (var b in _retired) b.Dispose();
        foreach (var k in _kept.Values) { k.Before?.Dispose(); foreach (var b in k.Inputs) b?.Dispose(); }
        _kept.Clear(); _keptNow.Clear(); _keepSeq = 0;
        _retired.Clear(); _hist.Clear(); _scan.Clear(); _blockKeys.Clear(); StatePos = 0;
    }
}
