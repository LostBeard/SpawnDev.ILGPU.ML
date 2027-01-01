using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

// Graph ops for Qwen4's PLE block (GGUF arch qwen4exp). Maths: Kernels/PleKernels.cs, GGUF/PleEmbedSource.cs.

/// <summary>
/// PLEEmbed: input_ids [1, seq] -> the n-gram hash embeddings [1, seq, dim]. The hash and the row reads run on
/// the host (<see cref="GGUF.PleEmbedSource"/>, set on the registry by the session): the ids are read back (seq
/// small values), 16 rows a token are fetched and the result is uploaded. attrs: dim; past_len (set by the
/// executor in decode mode: the absolute position of the first id).
/// </summary>
public sealed class PLEEmbedOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "PLEEmbed";

    /// <summary>The token ids are read back and the host uploads the rows they hash to: a recorded plan would keep the recorded token's rows. Unless the host has said the token (<see cref="PleStep"/>), or the table is on the device.</summary>
    public bool DispatchDependsOnData => reg.PleStep == null && reg.PleSource?.Table == null;

    private bool FromTheDevice(OnnxOpContext ctx, GGUF.PleEmbedSource source, int seq)
    {
        if (source.Table is not { } table || !table.Enter()) return false;
        try { reg.FusedDequantGather.GatherAxis0(table.View, ctx.Inputs[0].Data.SubView(0, seq), ctx.Outputs[0].Data.SubView(0, (long)seq * source.HeadDim), seq, source.HeadDim, source.TableRows, source.Type); return true; }
        finally { table.Leave(); }
    }

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var s = new int[inputs[0].Length + 1];
        Array.Copy(inputs[0], s, inputs[0].Length);
        s[^1] = HC.Int(attrs, "dim");
        return new[] { s };
    }

    private GGUF.PleEmbedSource Source(OnnxOpContext ctx) => reg.PleSource
        ?? throw new InvalidOperationException("PLEEmbed: no PleEmbedSource on the registry (the session sets it for a model with a PLE table).");

    public void Execute(OnnxOpContext ctx)
    {
        int seq = ctx.Inputs[0].ElementCount;
        var source = Source(ctx); int pastLen = ctx.GetInt("past_len", 0); if (FromTheDevice(ctx, source, seq)) return;
        if (reg.PleStep is { } step && seq == step.Tokens.Length)
        {
            if (source.Packed) step.Take(ctx, reg, source, source.PackedOf(step.Tokens, pastLen)); else step.Take(ctx, source.Embed(step.Tokens, pastLen));
            return;
        }
        float[] ids;
        using (var rb = reg.Accelerator.Allocate1D<float>(seq))
        {
            rb.View.CopyFrom(ctx.Inputs[0].Data.SubView(0, seq));
            ids = rb.GetAsArray1D();
        }
        if (source.Packed) reg.PleRows.Decode(ctx, reg, source, source.PackedOf(ToInts(ids), pastLen)); else Upload(ctx, source.Embed(ToInts(ids), pastLen));
    }

    public async Task ExecuteAsync(OnnxOpContext ctx)
    {
        int seq = ctx.Inputs[0].ElementCount;
        var source = Source(ctx); int pastLen = ctx.GetInt("past_len", 0); if (FromTheDevice(ctx, source, seq)) return;
        if (reg.PleStep is { } step && seq == step.Tokens.Length)
        {
            await step.TakeAsync(ctx, reg, source, pastLen).ConfigureAwait(false);
            return;
        }
        float[] ids;
        using (var rb = reg.Accelerator.Allocate1D<float>(seq))
        {
            rb.View.CopyFrom(ctx.Inputs[0].Data.SubView(0, seq));
            ids = await rb.CopyToHostAsync<float>(0, seq).ConfigureAwait(false);
        }
        if (source.Packed) reg.PleRows.Decode(ctx, reg, source, await source.PackedOfAsync(ToInts(ids), pastLen).ConfigureAwait(false)); else Upload(ctx, await source.EmbedAsync(ToInts(ids), pastLen).ConfigureAwait(false));
    }

    private static int[] ToInts(float[] ids)
    {
        var r = new int[ids.Length];
        for (int i = 0; i < r.Length; i++) r[i] = (int)ids[i];
        return r;
    }

    private static void Upload(OnnxOpContext ctx, float[] embd)
    {
        if (embd.Length != ctx.Outputs[0].ElementCount)
            throw new InvalidOperationException($"PLEEmbed: {embd.Length} values for an output of {ctx.Outputs[0].ElementCount}.");
        ctx.Outputs[0].Data.SubView(0, embd.Length).CopyFromCPU(embd);
    }
}

/// <summary>Rows of the table as the file has them, on the device, and which of them each head of each token takes: a kernel decodes them into the operator's output.</summary>
internal sealed class PleRows(Accelerator accelerator) : IDisposable
{
    private MemoryBuffer1D<byte, Stride1D.Dense>? _bytes; private MemoryBuffer1D<float, Stride1D.Dense>? _place;
    /// <summary>The rows' bytes, for the caller to replace: what the next token of a recorded step does.</summary>
    public ArrayView1D<byte, Stride1D.Dense> Replace() { _there = null; return _bytes!.View; }

    private byte[]? _there;

    /// <param name="step">For a recorded step: rows that are there already are not written again, so a recording of the same token and place holds the kernel alone (CUDA would record the copy with its place in host memory).</param>
    public void Decode(OnnxOpContext ctx, OperatorRegistry reg, GGUF.PleEmbedSource source, (byte[] Bytes, int[] Place) rows, bool step = false)
    {
        int n = rows.Place.Length; if ((long)n * source.HeadDim != ctx.Outputs[0].ElementCount) throw new InvalidOperationException($"PLEEmbed: {n} rows of {source.HeadDim} for an output of {ctx.Outputs[0].ElementCount}.");
        if (_bytes == null || _bytes.Length < rows.Bytes.Length) { _bytes?.Dispose(); _bytes = accelerator.Allocate1D<byte>(rows.Bytes.Length); }
        if (_place == null || _place.Length < n) { _place?.Dispose(); _place = accelerator.Allocate1D<float>(n); }
        if (!step || _there == null || !_there.AsSpan().SequenceEqual(rows.Bytes))
        {
            _bytes.View.SubView(0, rows.Bytes.Length).CopyFromCPU(rows.Bytes); _place.View.SubView(0, n).CopyFromCPU(Array.ConvertAll(rows.Place, p => (float)p)); _there = step ? rows.Bytes : null;
        }
        reg.FusedDequantGather.GatherAxis0(_bytes.View.SubView(0, rows.Bytes.Length), _place.View.SubView(0, n), ctx.Outputs[0].Data.SubView(0, (long)n * source.HeadDim), n, source.HeadDim, n, source.Type);
    }

    public void Dispose() { _bytes?.Dispose(); _place?.Dispose(); _bytes = null; _place = null; }
}

/// <summary>
/// The n-gram rows of a step whose token the host knows beforehand: they depend on the tokens alone. The operator then reads nothing back; it copies them from a buffer of their own, so that a recorded step
/// (<see cref="WebGPUDecodeCapture"/>) does the same work for every token once the host has put the next rows there (<see cref="FillAsync"/>). Not into the step's own tensor: that is shared with what runs before it.
/// </summary>
internal sealed class PleStep(Accelerator accelerator, params int[] tokens) : IDisposable
{
    private readonly Dictionary<string, MemoryBuffer1D<float, Stride1D.Dense>> _rows = new();
    private readonly Dictionary<string, PleRows> _packed = new();
    /// <summary>The step's tokens: one, or those a check step looks at together.</summary>
    public int[] Tokens { get; } = tokens;
    /// <summary>Steps that took their rows from here (tests).</summary>
    public int Taken { get; private set; }

    public void Take(OnnxOpContext ctx, float[] rows)
    {
        if (rows.Length != ctx.Outputs[0].ElementCount) throw new InvalidOperationException($"PLEEmbed: {rows.Length} values for an output of {ctx.Outputs[0].ElementCount}.");
        if (!_rows.TryGetValue(ctx.OutputNames[0], out var b)) _rows[ctx.OutputNames[0]] = b = accelerator.Allocate1D<float>(rows.Length);
        b.View.CopyFromCPU(rows); ctx.Outputs[0].Data.SubView(0, rows.Length).CopyFrom(b.View); Taken++;
    }

    /// <summary>The same with the rows as the file has them, one for each head in the heads' order: which row a head takes is recorded with the step, so two heads with the same row have it twice.</summary>
    public void Take(OnnxOpContext ctx, OperatorRegistry reg, GGUF.PleEmbedSource source, (byte[] Bytes, int[] Place) rows)
    {
        if (!_packed.TryGetValue(ctx.OutputNames[0], out var b)) _packed[ctx.OutputNames[0]] = b = new PleRows(accelerator);
        b.Decode(ctx, reg, source, (OnePerHead(rows, source), Enumerable.Range(0, rows.Place.Length).ToArray()), step: true); Taken++;
    }

    /// <summary>
    /// Reads the rows and takes them. The same rows again come from memory, without a wait: a CUDA recording has to end on the thread it began on, and a step that waits for the file goes on on another.
    /// </summary>
    public async Task TakeAsync(OnnxOpContext ctx, OperatorRegistry reg, GGUF.PleEmbedSource source, int pastLen)
    {
        var wanted = source.Rows(Tokens, pastLen); bool there = _read != null && _read.AsSpan().SequenceEqual(wanted);
        if (source.Packed) { if (!there) _packedRows = await source.PackedOfAsync(Tokens, pastLen).ConfigureAwait(false); _read = wanted; Take(ctx, reg, source, _packedRows); }
        else { if (!there) _floatRows = await source.EmbedAsync(Tokens, pastLen).ConfigureAwait(false); _read = wanted; Take(ctx, _floatRows!); }
    }
    private int[]? _read; private (byte[] Bytes, int[] Place) _packedRows; private float[]? _floatRows;

    private static byte[] OnePerHead((byte[] Bytes, int[] Place) rows, GGUF.PleEmbedSource source)
    {
        int size = (int)GGUF.GGMLTypes.TypeSize(source.Type, source.HeadDim); var all = new byte[(rows.Place.Length * size + 3) / 4 * 4];
        for (int i = 0; i < rows.Place.Length; i++) rows.Bytes.AsSpan(rows.Place[i] * size, size).CopyTo(all.AsSpan(i * size));
        return all;
    }

    /// <summary>The rows of <paramref name="next"/> at <paramref name="position"/>, for the recorded step about to be replayed.</summary>
    public Task FillAsync(GGUF.PleEmbedSource source, int next, int position, Action<IContiguousArrayView, byte[]> write) => FillAsync(source, new[] { next }, position, write);

    /// <summary>The same for a recorded step of several tokens.</summary>
    public async Task FillAsync(GGUF.PleEmbedSource source, int[] next, int position, Action<IContiguousArrayView, byte[]> write)
    {
        if (_packed.Count > 0) { var packed = OnePerHead(await source.PackedOfAsync(next, position).ConfigureAwait(false), source); foreach (var b in _packed.Values) write(b.Replace().BaseView, packed); }
        if (_rows.Count == 0) return;
        var rows = await source.EmbedAsync(next, position).ConfigureAwait(false);
        var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(rows.AsSpan()).ToArray(); foreach (var b in _rows.Values) write(b.View.BaseView, bytes);
    }

    public void Dispose() { foreach (var b in _rows.Values) b.Dispose(); _rows.Clear(); foreach (var b in _packed.Values) b.Dispose(); _packed.Clear(); }
}

/// <summary>PLEGate: inputs key [.., hc*n], query [.., hc*n] (both HCNorm outputs), value [.., n] -> gated [.., hc*n]. attrs: hc.</summary>
public sealed class PLEGateOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "PLEGate";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { (int[])inputs[0].Clone() };
    public void Execute(OnnxOpContext ctx)
    {
        int hc = ctx.GetInt("hc"), width = ctx.Inputs[0].Shape[^1], n = width / hc;
        reg.Ple.Gate(ctx.Inputs[0].Data, ctx.Inputs[1].Data, ctx.Inputs[2].Data, ctx.Outputs[0].Data,
            ctx.Inputs[0].ElementCount / width, n, hc);
    }
}

/// <summary>PLEConv: inputs x [1, seq, C] (the normed gated value), w [C, K], res [1, seq, C], gated [1, seq, C] ->
/// res + gated + silu(dilated causal depthwise conv of x). attrs: dilation, layer; past_len in a decode-mode run.</summary>
public sealed class PLEConvOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "PLEConv";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { (int[])inputs[0].Clone() };
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0];
        int C = x.Shape[^1], seq = x.ElementCount / C, K = ctx.Inputs[1].ElementCount / C, dil = ctx.GetInt("dilation", 1);
        // Decode mode: the (K-1)*dil rows before this call live in the RecurrentStateCache (see GatedDeltaNetOperator).
        var cache = reg.RecurrentState;
        int layer = ctx.GetInt("layer", -1), pastLen = ctx.GetInt("past_len", 0), rows = (K - 1) * dil;
        bool stateful = cache != null && layer >= 0;
        var rent = stateful ? null : ctx.Pool.Rent(new[] { Math.Max(1, rows), C }, "ple_hist0");
        var hist = stateful ? cache!.History(layer, Kernels.RecurrentStateCache.SlotPleConv, rows, C) : rent!.Data;
        try
        {
            if ((!stateful || pastLen == 0) && rows > 0) reg.GatedDeltaNetOps.Zero(hist.SubView(0, (long)rows * C), rows * C);
            reg.Ple.ConvAdd(x.Data, ctx.Inputs[1].Data, hist, ctx.Inputs[2].Data, ctx.Inputs[3].Data, ctx.Outputs[0].Data, seq, C, K, dil);
            if (stateful) cache!.Push(layer, Kernels.RecurrentStateCache.SlotPleConv, x.Data, seq, pastLen);
        }
        finally { if (rent != null) ctx.Pool.Return(rent); }
    }
}
