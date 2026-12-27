using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML;

// The states that describe one cursor (Gated DeltaNet, n-gram convolution, sparse attention, short convolution), kept at a few places of the context. K/V rows are addressed by position: a prompt that begins like the one before can go
// on wherever the two part. A state cannot, so without these copies a new conversation with the same system text, or one changed token in an earlier turn, had the whole prompt read again.
public partial class InferenceSession
{
    /// <summary>Places of the context whose states can be kept at a time (<see cref="KeepStates"/>). Each takes as much device memory as the states themselves: 66 MB in Qwen4-35B-A3B.</summary>
    internal const int KeptStates = 2;

    private sealed class StateMark
    {
        public int At = -1;             // tokens before the place; -1: nothing is kept
        public ShortConvStateCache.Snapshot? Conv; public RecurrentStateCache.Snapshot? Recurrent, Mtp;
        public MemoryBuffer1D<float, Stride1D.Dense>? MtpRow; public bool HasMtp;
        public void Free() { At = -1; HasMtp = false; Conv?.Dispose(); Recurrent?.Dispose(); Mtp?.Dispose(); MtpRow?.Dispose(); Conv = null; Recurrent = Mtp = null; MtpRow = null; }
    }
    private readonly StateMark[] _marks = Enumerable.Range(0, KeptStates).Select(_ => new StateMark()).ToArray();

    /// <summary>Whether the model has states that describe one cursor only (<see cref="GoOnFrom"/>).</summary>
    internal bool HasCursorStates => _convStateCache != null || _recurrentState != null;

    /// <summary>The place a mark was kept at, or -1 (tests).</summary>
    internal int KeptAt(int mark) => _marks[mark].At;

    private bool StatesAreAt(int position) =>
        !(_recurrentState is { NumStates: > 0 } r && r.StatePos != position) && !(_convStateCache is { NumLayers: > 0 } c && c.StatePos != position);

    /// <summary>Keeps a copy of the states as they are now, at <see cref="DecodePastLen"/>, in place of what <paramref name="mark"/> (0 to <see cref="KeptStates"/> - 1) held. Never while a step is recorded: the copy would become part of the recording.</summary>
    internal void KeepStates(int mark)
    {
        var m = _marks[mark]; m.At = -1;
        if (!HasCursorStates || DecodePastLen <= 0 || !StatesAreAt(DecodePastLen)) return;
        _convStateCache?.Save(ref m.Conv); _recurrentState?.Save(ref m.Recurrent);
        m.HasMtp = MtpReady && _mtp is { State: not null, LastRow: not null };
        if (m.HasMtp)
        {
            var row = _mtp!.LastRow!; _mtp.State!.Save(ref m.Mtp);
            if (m.MtpRow == null || m.MtpRow.Length != row.Length) { m.MtpRow?.Dispose(); m.MtpRow = _accelerator.Allocate1D<float>(row.Length); }
            m.MtpRow.View.CopyFrom(row.View);
        }
        m.At = DecodePastLen;
    }

    /// <summary>
    /// Moves the cursor to where a prompt can go on whose first <paramref name="common"/> tokens are the ones in the cache, and returns it: there if the states are there (or the model has none), else at the last kept place before it, else
    /// 0, an empty context (<see cref="ResetGGUFDecode"/>). What was kept behind that place is forgotten: the rows there are written over.
    /// </summary>
    internal int GoOnFrom(int common)
    {
        if (common > 0 && !StatesAreAt(common))
        {
            StateMark? best = null; foreach (var m in _marks) if (m.At > 0 && m.At <= common && (best == null || m.At > best.At)) best = m;
            common = best?.At ?? 0;
            if (best != null)
            {
                if (best.Conv != null) _convStateCache?.RestoreSnapshot(best.Conv);
                if (best.Recurrent != null) _recurrentState?.RestoreSnapshot(best.Recurrent);
                if (_mtp != null)
                {
                    if (best.HasMtp) { _mtp.State!.RestoreSnapshot(best.Mtp!); _mtp.LastRow!.View.CopyFrom(best.MtpRow!.View); }
                    _mtp.Upto = best.HasMtp ? common : -1;      // -1: the block has not seen all of it, so no drafts until the next empty context
                }
            }
        }
        if (common <= 0) { ResetGGUFDecode(); return 0; }
        SetGGUFDecodePastLen(common);
        return common;
    }

    /// <summary>
    /// Reads <paramref name="tokens"/> from the cursor on and keeps the states at the places <paramref name="keep"/> names (positions of the context, rising, with their marks). A place inside the tokens cuts them there: one more pass
    /// through the model, however short. <paramref name="upload"/> puts a piece on the device, <paramref name="step"/> runs it. Returns the last piece's outputs.
    /// </summary>
    /// <summary>
    /// Read a prompt one token per pass instead of all of it in one pass. Null (the default) = on for the CPU backends (CPU,
    /// Velocity), off elsewhere. Measured 2026-12-25 (Gemma 4 E2B Q4_0, Velocity, 2x Xeon E5 v3/v4): a 1-row pass 6.2 s, a
    /// 2-row pass 353 s. The multi-row kernels (tiled, barriers, shared memory) are built for GPUs, and on a CPU backend every
    /// barrier stops all the emulated threads, so N one-row passes are far cheaper than one N-row pass there.
    /// 2026-12-26: with the host paths on (Kernels.CpuOps + the CPU SIMD matmul) one pass is the faster one on those backends:
    /// E2B on Velocity, a chat turn's first token ~2.0 s row by row vs ~0.3-0.5 s in one pass, same tokens; so the CPU backends
    /// read row by row only when the host paths are off (AVX2/FMA missing, or GGUF_CPU_OPS=0 / GGUF_CPU_SIMD=0).
    /// </summary>
    public bool? RowByRowPrefill { get; set; }

    /// <summary>Process-wide default for <see cref="RowByRowPrefill"/> when a session doesn't set it (env GGUF_ROW_PREFILL=0/1).
    /// Null = the backend rule. For A/B runs: with the small ops on the host (Kernels.CpuOps) the multi-row cliff may be gone.</summary>
    public static bool? RowByRowPrefillDefault = Environment.GetEnvironmentVariable("GGUF_ROW_PREFILL") switch { "0" => false, "1" => true, _ => null };

    // private bool PrefillRowByRow => RowByRowPrefill ?? _accelerator.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Velocity;
    // private bool PrefillRowByRow => RowByRowPrefill ?? RowByRowPrefillDefault ?? _accelerator.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Velocity;
    private bool PrefillRowByRow => RowByRowPrefill ?? RowByRowPrefillDefault
        ?? (_accelerator.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Velocity
            && !(Kernels.CpuOps.Applies(_accelerator) && Kernels.FusedDequantMatMul.EnableCpuSimd));

    internal async Task<Dictionary<string, Tensor>> RunPromptAsync(int[] tokens, IReadOnlyList<(int At, int Mark)> keep, Func<int[], Tensor> upload, Func<Dictionary<string, Tensor>, Task<Dictionary<string, Tensor>>> step)
    {
        int start = DecodePastLen, done = 0;
        foreach (var (at, mark) in keep)
        {
            int upTo = at - start;
            if (upTo <= done || upTo >= tokens.Length) continue;
            //var unread = await step(new() { ["input_ids"] = upload(tokens[done..upTo]) }).ConfigureAwait(false);
            var unread = await RunPieceAsync(tokens[done..upTo], upload, step).ConfigureAwait(false);
            if (!OutputsLiveUntilNextRun) ReturnOutputs(unread);
            KeepStates(mark); done = upTo;
            await _accelerator.SynchronizeAsync().ConfigureAwait(false);        // the next piece may be put where this one is still read from
        }
        //var outputs = await step(new() { ["input_ids"] = upload(done == 0 ? tokens : tokens[done..]) }).ConfigureAwait(false);
        var outputs = await RunPieceAsync(done == 0 ? tokens : tokens[done..], upload, step).ConfigureAwait(false);
        foreach (var (at, mark) in keep) if (at == start + tokens.Length) KeepStates(mark);
        return outputs;
    }

    // One piece of a prompt: one pass, or (PrefillRowByRow) one pass per token, returning the last token's outputs.
    private async Task<Dictionary<string, Tensor>> RunPieceAsync(int[] piece, Func<int[], Tensor> upload, Func<Dictionary<string, Tensor>, Task<Dictionary<string, Tensor>>> step)
    {
        if (!PrefillRowByRow || piece.Length <= 1)
            return await step(new() { ["input_ids"] = upload(piece) }).ConfigureAwait(false);
        for (int i = 0; i < piece.Length - 1; i++)
        {
            var unread = await step(new() { ["input_ids"] = upload(new[] { piece[i] }) }).ConfigureAwait(false);
            if (!OutputsLiveUntilNextRun) ReturnOutputs(unread);
            await _accelerator.SynchronizeAsync().ConfigureAwait(false);        // the next token's upload may reuse this one's buffer
        }
        return await step(new() { ["input_ids"] = upload(new[] { piece[^1] }) }).ConfigureAwait(false);
    }

    private void ForgetMarksBehind(int position) { foreach (var m in _marks) if (m.At > position) m.At = -1; }
    private void FreeMarks() { foreach (var m in _marks) m.Free(); }
}
