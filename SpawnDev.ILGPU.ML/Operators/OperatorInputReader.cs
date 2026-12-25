using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// Reads an operator input as host floats, whether it is a compile-time constant or a live GPU tensor.
/// </summary>
/// <remarks>
/// <see cref="OnnxOpContext.TryGetInputValues"/> only ever returns COMPILE-TIME constants - it looks the
/// name up in <c>ConstantValues</c> and returns null for anything else. An operator that treats that null
/// as "cannot run" therefore cannot run at all on real data.
/// <para>
/// ⚠️ That is exactly how <c>LSTM</c>, <c>GRU</c> and <c>RNN</c> came to be advertised in
/// <c>BuiltinOpTypes</c> while producing NOTHING: each opened with
/// <c>if (wVals == null || rVals == null) return;</c> and <c>if (xVals == null) return;</c>, and X is the
/// runtime input, so every real inference returned having left its output buffer untouched. No exception,
/// no warning. Found by <c>tools/audit-operator-support.cs</c>.
/// </para>
/// <para>
/// The staging pattern here is the one <c>EinsumOperator</c> and <c>MoEOperator</c> already use:
/// GPU-&gt;GPU <c>CopyFrom</c> into a staging buffer (valid on every backend) then a readback. The sync
/// readback throws on WebGPU/WebGL/Wasm, which is why <c>ReadAsync</c> exists and why operators using this
/// must implement <c>ExecuteAsync</c> to be browser-safe.
/// </para>
/// </remarks>
internal static class OperatorInputReader
{
    /// <summary>
    /// Host values for input <paramref name="index"/>, or null if it is absent or unreadable
    /// synchronously (a browser backend - use <see cref="ReadAsync"/> there).
    /// </summary>
    public static float[]? Read(OperatorRegistry reg, OnnxOpContext ctx, int index)
    {
        if (index >= ctx.Inputs.Length) return null;
        var constVals = ctx.TryGetInputValues(index);
        if (constVals != null) return constVals;

        var tensor = ctx.Inputs[index];
        int count = tensor.ElementCount;
        if (count <= 0) return null;
        ThrowIfCapturing(reg, ctx, index);
        try
        {
            using var staging = reg.Accelerator.Allocate1D<float>(count);
            staging.View.SubView(0, count).CopyFrom(tensor.Data.SubView(0, count));
            reg.Accelerator.Synchronize();
            return staging.GetAsArray1D();
        }
        catch (NotSupportedException)
        {
            // Browser backends cannot read back synchronously. Returning null here is honest: the caller
            // must either use ReadAsync or fail loudly. Returning zeros would be the silent wrong answer
            // this whole class exists to remove.
            return null;
        }
    }

    /// <summary>Browser-safe host values for input <paramref name="index"/>, or null if absent.</summary>
    public static async Task<float[]?> ReadAsync(OperatorRegistry reg, OnnxOpContext ctx, int index)
    {
        if (index >= ctx.Inputs.Length) return null;
        var constVals = ctx.TryGetInputValues(index);
        if (constVals != null) return constVals;

        var tensor = ctx.Inputs[index];
        int count = tensor.ElementCount;
        if (count <= 0) return null;
        ThrowIfCapturing(reg, ctx, index);
        using var staging = reg.Accelerator.Allocate1D<float>(count);
        staging.View.SubView(0, count).CopyFrom(tensor.Data.SubView(0, count));
        return await staging.CopyToHostAsync<float>(0, count);
    }

    /// <summary>
    /// A device readback (an allocation, a copy and a synchronize) inside a CUDA graph capture window (GraphExecutor.SuppressDrains) is illegal:
    /// it invalidates the capture or takes the process down (an access violation at ZipVoice's encoder_pos If, 2026-11-04). The value must be
    /// known on the host by then (the warm passes seed every runtime value the capture pass reads); if it is not, refuse the capture cleanly.
    /// </summary>
    private static void ThrowIfCapturing(OperatorRegistry reg, OnnxOpContext ctx, int index)
    {
        // CUDA only: a WebGPU capture records dispatches and keeps its drains (GraphExecutor.KeepDrainsDuringCapture); a readback is legal there.
        if (!Graph.GraphExecutor.SuppressDrains || reg.Accelerator.AcceleratorType != global::ILGPU.Runtime.AcceleratorType.Cuda) return;
        var name = index < ctx.InputNames.Length ? ctx.InputNames[index] : $"input {index}";
        throw new InvalidOperationException($"'{name}' has no host value inside a CUDA graph capture pass and reading it back from the device "
            + "is illegal there; the warm passes did not seed it, so this graph cannot be captured as is.");
    }

    /// <summary>
    /// Host values for a STATIC input (a weight), cached by tensor name.
    /// </summary>
    /// <remarks>
    /// A recurrent layer re-reads W and R on every call, and a VAD runs ~31 times a second, so reading
    /// them back per frame is pure waste - they never change for the life of the session.
    /// <para>
    /// ⚠️ Cache ONLY genuinely static inputs. <c>initial_h</c> / <c>initial_c</c> look like
    /// weights and are NOT: Silero VAD passes its LSTM state in as graph inputs and expects the new state
    /// back each frame, so caching those would freeze the detector's memory at the first frame it saw.
    /// </para>
    /// </remarks>
    public static float[]? ReadCached(OperatorRegistry reg, OnnxOpContext ctx, int index,
        Dictionary<string, float[]> cache)
    {
        if (index >= ctx.Inputs.Length) return null;
        var name = index < ctx.InputNames.Length ? ctx.InputNames[index] : null;
        if (!string.IsNullOrEmpty(name) && cache.TryGetValue(name, out var hit)) return hit;

        var vals = Read(reg, ctx, index);
        if (vals != null && !string.IsNullOrEmpty(name)) cache[name] = vals;
        return vals;
    }

    /// <summary>Browser-safe <see cref="ReadCached"/>.</summary>
    public static async Task<float[]?> ReadCachedAsync(OperatorRegistry reg, OnnxOpContext ctx, int index,
        Dictionary<string, float[]> cache)
    {
        if (index >= ctx.Inputs.Length) return null;
        var name = index < ctx.InputNames.Length ? ctx.InputNames[index] : null;
        if (!string.IsNullOrEmpty(name) && cache.TryGetValue(name, out var hit)) return hit;

        var vals = await ReadAsync(reg, ctx, index).ConfigureAwait(false);
        if (vals != null && !string.IsNullOrEmpty(name)) cache[name] = vals;
        return vals;
    }

    /// <summary>
    /// Host values for input <paramref name="index"/>, or throws if unreadable.
    /// Prefer this over Fill-zeros / CopyFrom-identity when an op cannot run without host data.
    /// </summary>
    public static float[] Require(OperatorRegistry reg, OnnxOpContext ctx, int index, string opType, string inputLabel)
    {
        var vals = Read(reg, ctx, index);
        if (vals == null)
            throw new NotSupportedException(
                $"{opType} could not read input '{inputLabel}' (index {index}). " +
                "On browser backends implement ExecuteAsync and use ReadAsync; " +
                "never Fill zeros or pass the input through unchanged.");
        return vals;
    }

    /// <summary>The values of several inputs that may be left out: null for one that is, and an exception for one that is there and cannot be read.</summary>
    public static float[]?[] ReadGiven(OperatorRegistry reg, OnnxOpContext ctx, string opType, params (int Index, string Name)[] inputs)
        => Array.ConvertAll(inputs, i => IsGiven(ctx, i.Index) ? Require(reg, ctx, i.Index, opType, i.Name) : null);

    /// <summary>Browser-safe <see cref="ReadGiven"/>.</summary>
    public static async Task<float[]?[]> ReadGivenAsync(OperatorRegistry reg, OnnxOpContext ctx, string opType, params (int Index, string Name)[] inputs)
    {
        var values = new float[]?[inputs.Length];
        for (int i = 0; i < inputs.Length; i++)
            if (IsGiven(ctx, inputs[i].Index)) values[i] = await RequireAsync(reg, ctx, inputs[i].Index, opType, inputs[i].Name).ConfigureAwait(false);
        return values;
    }

    private static bool IsGiven(OnnxOpContext ctx, int index) => index < ctx.Inputs.Length && ctx.Inputs[index] is { ElementCount: > 0 };

    /// <summary>Browser-safe host values, or throws (same contract as <see cref="Require"/>).</summary>
    public static async Task<float[]> RequireAsync(OperatorRegistry reg, OnnxOpContext ctx, int index, string opType, string inputLabel)
    {
        var vals = await ReadAsync(reg, ctx, index).ConfigureAwait(false);
        if (vals == null)
            throw new NotSupportedException(
                $"{opType} could not read input '{inputLabel}' (index {index}).");
        return vals;
    }
}
