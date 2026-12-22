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
/// Histories are keyed by (layer, slot): slot 0 = a Gated DeltaNet block's conv input, slot 1 = a PLE conv input.
/// </summary>
public sealed class RecurrentStateCache : IDisposable
{
    public const int SlotGdnConv = 0, SlotPleConv = 1;

    private readonly Accelerator _accelerator;

    private sealed class Hist
    {
        public int Rows, Width;
        public MemoryBuffer1D<float, Stride1D.Dense> Active = null!;    // the previous Rows rows, oldest first
        public MemoryBuffer1D<float, Stride1D.Dense> Scratch = null!;   // staging for the update
    }

    private readonly Dictionary<(int Layer, int Slot), Hist> _hist = new();
    private readonly Dictionary<int, MemoryBuffer1D<float, Stride1D.Dense>> _scan = new();

    public RecurrentStateCache(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>Number of buffers holding state (0 = the model has no such block).</summary>
    public int NumStates => _hist.Count + _scan.Count;

    /// <summary>The absolute position the state describes: what a step at cursor pastLen == StatePos needs.</summary>
    public int StatePos { get; private set; }

    /// <summary>The live history of (layer, slot): [rows, width], oldest first. Zero for a fresh sequence: the
    /// caller zeroes it (in dispatch order) when its cursor is 0.</summary>
    public ArrayView1D<float, Stride1D.Dense> History(int layer, int slot, int rows, int width)
    {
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

    /// <summary>Advance the history of (layer, slot) by this step's rows x [seq, width]: it becomes the last Rows
    /// rows of [history ++ x]. Call AFTER the dispatch that reads the history (the copies are ordered behind it).
    /// Sets <see cref="StatePos"/> to pastLen + seq.</summary>
    public void Push(int layer, int slot, ArrayView1D<float, Stride1D.Dense> x, int seq, int pastLen)
    {
        StatePos = pastLen + seq;
        if (!_hist.TryGetValue((layer, slot), out var h) || h.Rows <= 0) return;
        int w = h.Width, rows = h.Rows, total = rows + seq;
        var dst = h.Scratch.View;
        for (int i = 0; i < rows; i++)
        {
            int virt = total - rows + i;              // row of the virtual sequence [history ++ x]
            var dstRow = dst.SubView((long)i * w, w);
            if (virt < rows) dstRow.CopyFrom(h.Active.View.SubView((long)virt * w, w));
            else dstRow.CopyFrom(x.SubView((long)(virt - rows) * w, w));
        }
        // Commit Scratch -> Active: FIXED bindings, never a swap (a captured WebGPU decode plan re-executes these
        // copies with the bindings it recorded).
        h.Active.View.CopyFrom(h.Scratch.View);
    }

    /// <summary>The persistent scan state of a Gated DeltaNet block (updated in place by the scan kernel).</summary>
    public ArrayView1D<float, Stride1D.Dense> ScanState(int layer, int elems)
    {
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

    /// <summary>Record the cursor the state now describes (a block without a history still advances it).</summary>
    public void Advance(int pastLen, int seq) => StatePos = pastLen + seq;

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

    public Snapshot CreateSnapshot()
    {
        var s = new Snapshot { StatePos = StatePos };
        foreach (var (k, h) in _hist) { var b = _accelerator.Allocate1D<float>(h.Active.Length); b.View.CopyFrom(h.Active.View); s.Hist[k] = b; }
        foreach (var (k, st) in _scan) { var b = _accelerator.Allocate1D<float>(st.Length); b.View.CopyFrom(st.View); s.Scan[k] = b; }
        return s;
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
        _hist.Clear(); _scan.Clear(); StatePos = 0;
    }
}
