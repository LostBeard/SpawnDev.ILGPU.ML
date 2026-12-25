using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Onnx;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// Loop (ONNX 1 and later): the body runs until its condition is false or the trip count is reached, hands its states on from step to step, and may add a row to
/// each scan output at every step. Both ends are optional: without a trip count the condition alone decides.
/// </summary>
/// <remarks>
/// How often it runs, and so how many rows a scan output has, is only known afterwards; a state may even change its shape from step to step. The shapes
/// <see cref="InferOutputShapes"/> gives are a prediction with the right number of dimensions, the outputs take the real ones after the run.
/// </remarks>
public class LoopOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Loop";

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var body = BodyRun.BodyOf(attrs, OpType);
        int states = Math.Max(0, inputs.Length - 2);                         // inputs: trip count, condition, states
        var shapes = new int[Math.Max(1, body.Outputs.Count - 1)][];         // the body's outputs: condition, states, rows
        shapes[0] = new[] { 1 };
        for (int k = 0; k + 1 < body.Outputs.Count; k++)
        {
            var declared = SubgraphShapes.Predicted(body.Outputs[k + 1], out bool isKnown);
            shapes[k] = k >= states ? declared.Prepend(1).ToArray() : isKnown ? declared : inputs[k + 2];
        }
        return shapes;
    }

    public void Execute(OnnxOpContext ctx) => RunAsync(ctx, false).GetAwaiter().GetResult();   // nothing is awaited: every read is a blocking one
    public Task ExecuteAsync(OnnxOpContext ctx) => RunAsync(ctx, true);

    private async Task RunAsync(OnnxOpContext ctx, bool canWait)
    {
        var body = BodyRun.BodyOf(ctx.Attributes, OpType);
        var run = new BodyRun(reg, ctx, body, canWait);
        double trips = await run.ScalarAsync(0) ?? double.PositiveInfinity;
        bool go = (await run.ScalarAsync(1) ?? 1f) != 0f;
        int states = Math.Max(0, ctx.Inputs.Length - 2), rows = body.Outputs.Count - 1 - states;
        if (rows < 0 || body.Inputs.Count != states + 2)
            throw new InvalidOperationException($"Loop: {states} states, but its body has {body.Inputs.Count} inputs and {body.Outputs.Count} outputs.");

        var inputs = new Tensor[states + 2];
        var values = new float[]?[states + 2];                               // what the host knows of them
        inputs[0] = run.OwnInput(0); inputs[1] = run.OwnInput(1);
        for (int i = 0; i < states; i++) { inputs[i + 2] = ctx.Inputs[i + 2]; values[i + 2] = ctx.TryGetInputValues(i + 2); run.SetList(i + 2, ctx.TryGetHostInput(i + 2)); }
        values[1] = new[] { 1f };
        if (go && trips > 0) run.Upload(inputs[1], values[1]!);

        bool? known = run.ConditionAfterStep();
        var stacks = new RowStack[rows];
        for (int k = 0; k < rows; k++) stacks[k] = new RowStack(ctx, trips);
        for (int step = 0; go && step < trips; step++)
        {
            values[0] = new[] { (float)step };
            run.Upload(inputs[0], values[0]!);
            var outputs = await run.StepAsync(inputs, values);
            go = known ?? await run.ReadScalarAsync(outputs[0]) != 0f;
            for (int k = 0; k < rows; k++) stacks[k].Put(step, outputs[1 + states + k]);
            run.HandOn(outputs.AsSpan(1, states), inputs.AsSpan(2, states), 1, 2);
            Array.Clear(values, 2, states);
        }

        for (int i = 0; i < states && i < ctx.Outputs.Length; i++)
            if (run.TakeList(i + 2) is { } list) ctx.SetHostOutput(i, list);
            else SubgraphOutputCopy.CopyOrAdopt(reg, ctx, i, inputs[i + 2], body.Outputs[i + 1].Name);
        for (int k = 0; k < rows && states + k < ctx.Outputs.Length; k++)
            SubgraphOutputCopy.CopyOrAdopt(reg, ctx, states + k, stacks[k].ToTensor(body.Outputs[1 + states + k]), body.Outputs[1 + states + k].Name);
        run.GiveBack();
    }
}

/// <summary>
/// Scan (ONNX 8 and later): the body runs once for each element of the scanned inputs, hands its states on, and adds an element to each scan output. Axes and
/// directions of both are attributes. Version 8 had one input more in front (the lengths, optional) and a batch dimension in front of everything.
/// </summary>
public class ScanOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Scan";

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var body = BodyRun.BodyOf(attrs, OpType);
        var layout = new Layout(body, inputs.Length, attrs);
        var scanned = inputs[layout.First + layout.States];
        int steps = layout.Batched ? At(scanned, 1) : At(scanned, Axis(layout.InputAxes, 0, scanned.Length));
        var shapes = new int[body.Outputs.Count][];
        for (int k = 0; k < shapes.Length; k++)
        {
            var declared = SubgraphShapes.Predicted(body.Outputs[k], out bool isKnown);
            if (layout.Batched) shapes[k] = (k < layout.States ? new[] { inputs[layout.First][0] } : new[] { inputs[layout.First][0], steps }).Concat(declared).ToArray();
            else if (k < layout.States) shapes[k] = isKnown ? declared : inputs[k];
            else
            {
                var stacked = declared.ToList();
                stacked.Insert(Axis(layout.OutputAxes, k - layout.States, declared.Length + 1), steps);
                shapes[k] = stacked.ToArray();
            }
        }
        return shapes;
        static int At(int[] shape, int axis) => axis < shape.Length ? shape[axis] : 1;
    }

    public void Execute(OnnxOpContext ctx) => RunAsync(ctx, false).GetAwaiter().GetResult();   // nothing is awaited: every read is a blocking one
    public Task ExecuteAsync(OnnxOpContext ctx) => RunAsync(ctx, true);

    private static int Axis(int[] axes, int i, int rank)
    {
        int axis = i < axes.Length ? axes[i] : 0;
        return axis < 0 ? axis + rank : axis;
    }

    /// <summary>Which inputs and outputs are states, which are scanned, and how.</summary>
    private readonly struct Layout
    {
        public readonly bool Batched;
        public readonly int First, States, Scanned;
        public readonly int[] InputAxes, OutputAxes, InputDirections, OutputDirections;

        public Layout(OnnxGraphProto body, int inputs, Dictionary<string, object> attrs)
        {
            int[] Ints(string name) => attrs.TryGetValue(name, out var v) ? v as int[] ?? (v as long[])?.Select(x => (int)x).ToArray() ?? Array.Empty<int>() : Array.Empty<int>();
            Batched = inputs == body.Inputs.Count + 1;
            First = Batched ? 1 : 0;
            Scanned = attrs.TryGetValue("num_scan_inputs", out var n) ? Convert.ToInt32(n) : 1;
            States = inputs - First - Scanned;
            if (States < 0 || Scanned < 1 || body.Inputs.Count != States + Scanned || body.Outputs.Count < States)
                throw new InvalidOperationException($"Scan: {inputs} inputs, {Scanned} of them scanned, but its body has {body.Inputs.Count} inputs and {body.Outputs.Count} outputs.");
            InputAxes = Ints("scan_input_axes"); OutputAxes = Ints("scan_output_axes");
            InputDirections = Ints(Batched ? "directions" : "scan_input_directions"); OutputDirections = Ints("scan_output_directions");
        }
    }

    private async Task RunAsync(OnnxOpContext ctx, bool canWait)
    {
        var body = BodyRun.BodyOf(ctx.Attributes, OpType);
        var run = new BodyRun(reg, ctx, body, canWait);
        var layout = new Layout(body, ctx.Inputs.Length, ctx.Attributes);
        var states = ctx.Inputs.Skip(layout.First).Take(layout.States).ToArray();
        var scanned = ctx.Inputs.Skip(layout.First + layout.States).ToArray();
        if (!layout.Batched)
        {
            for (int i = 0; i < scanned.Length; i++) scanned[i] = ToFront(ctx, scanned[i], Axis(layout.InputAxes, i, scanned[i].Shape.Length));
            var values = new float[]?[layout.States];
            for (int i = 0; i < values.Length; i++) values[i] = ctx.TryGetInputValues(i);
            int steps = scanned[0].Shape[0];
            var (last, stacks) = await ScanAsync(ctx, run, layout, states, values, scanned, steps, steps);
            for (int i = 0; i < layout.States && i < ctx.Outputs.Length; i++) SubgraphOutputCopy.CopyOrAdopt(reg, ctx, i, last[i], body.Outputs[i].Name);
            for (int k = 0; k < stacks.Length && layout.States + k < ctx.Outputs.Length; k++)
            {
                var declared = body.Outputs[layout.States + k];
                var stacked = stacks[k].ToTensor(declared);
                SubgraphOutputCopy.CopyOrAdopt(reg, ctx, layout.States + k, FromFront(ctx, stacked, Axis(layout.OutputAxes, k, stacked.Shape.Length)), declared.Name);
            }
            run.GiveBack();
            return;
        }

        int batch = ctx.Inputs[layout.First].Shape[0], length = scanned[0].Shape[1];
        var lengths = await run.ValuesAsync(0);
        var all = new RowStack[body.Outputs.Count];
        for (int k = 0; k < all.Length; k++) all[k] = new RowStack(ctx, batch);
        for (int b = 0; b < batch; b++)
        {
            var (last, stacks) = await ScanAsync(ctx, run, layout, states.Select(t => Element(t, b)).ToArray(), new float[]?[layout.States], scanned.Select(t => Element(t, b)).ToArray(),
                lengths != null ? (int)lengths[b] : length, length);
            for (int i = 0; i < layout.States; i++) all[i].Put(b, last[i]);
            for (int k = 0; k < stacks.Length; k++) all[layout.States + k].Put(b, stacks[k].ToTensor(body.Outputs[layout.States + k]));
            run.GiveBack();
        }
        for (int k = 0; k < all.Length && k < ctx.Outputs.Length; k++) SubgraphOutputCopy.CopyOrAdopt(reg, ctx, k, all[k].ToTensor(body.Outputs[k]), body.Outputs[k].Name);
    }

    /// <summary>One sequence: <paramref name="steps"/> elements of <paramref name="length"/> (the rest of the scan outputs is 0).</summary>
    private static async Task<(Tensor[] Last, RowStack[] Stacks)> ScanAsync(OnnxOpContext ctx, BodyRun run, Layout layout, Tensor[] states, float[]?[] values, Tensor[] scanned, int steps, int length)
    {
        int rows = run.Body.Outputs.Count - layout.States;
        var inputs = new Tensor[layout.States + scanned.Length];
        var known = new float[]?[inputs.Length];
        states.CopyTo(inputs, 0); values.CopyTo(known, 0);
        // an element is copied out: a body that reads the whole input too would bind one buffer twice, which WebGPU refuses
        for (int i = 0; i < scanned.Length; i++) inputs[layout.States + i] = run.OwnInput(layout.States + i, scanned[i].Shape[1..]);
        var stacks = new RowStack[rows];
        for (int k = 0; k < rows; k++) stacks[k] = new RowStack(ctx, length, zeroRest: steps < length ? length : 0);
        for (int step = 0; step < steps; step++)
        {
            for (int i = 0; i < scanned.Length; i++)
            {
                int at = i < layout.InputDirections.Length && layout.InputDirections[i] == 1 ? steps - 1 - step : step;
                Copy(Element(scanned[i], at), inputs[layout.States + i]);
            }
            var outputs = await run.StepAsync(inputs, known);
            for (int k = 0; k < rows; k++) stacks[k].Put(k < layout.OutputDirections.Length && layout.OutputDirections[k] == 1 ? steps - 1 - step : step, outputs[layout.States + k]);
            run.HandOn(outputs.AsSpan(0, layout.States), inputs.AsSpan(0, layout.States), 0, 0);
            Array.Clear(known, 0, layout.States);
        }
        return (inputs[..layout.States], stacks);
    }

    /// <summary>Element <paramref name="i"/> of the first dimension: a view.</summary>
    private static Tensor Element(Tensor t, int i)
    {
        var shape = t.Shape[1..];
        int size = TensorHelpers.ElementCount(shape);
        return new Tensor(t.Data.SubView((long)i * size, size), shape);
    }

    private static void Copy(Tensor from, Tensor to)
    {
        int n = from.ElementCount;
        if (n > 0) to.Data.SubView(0, n).CopyFrom(from.Data.SubView(0, n));
    }

    private Tensor ToFront(OnnxOpContext ctx, Tensor t, int axis)
        => axis == 0 ? t : Permuted(ctx, t, Enumerable.Range(0, t.Shape.Length).Where(d => d != axis).Prepend(axis).ToArray());

    private Tensor FromFront(OnnxOpContext ctx, Tensor t, int axis)
        => axis == 0 ? t : Permuted(ctx, t, Enumerable.Range(0, t.Shape.Length).Select(d => d < axis ? d + 1 : d == axis ? 0 : d).ToArray());

    private Tensor Permuted(OnnxOpContext ctx, Tensor t, int[] perm)
    {
        var moved = ctx.Pool.Rent(perm.Select(d => t.Shape[d]).ToArray());
        if (t.ElementCount > 0) reg.Transpose.Transpose(t.Data, moved.Data, t.Shape, perm);
        return moved;
    }
}

/// <summary>The steps of one Loop or Scan: runs the body, hands its states on from step to step and reads what the host has to know.</summary>
/// <remarks>
/// The states of a step are the body's own output buffers: nothing is copied. They go back to the body's pool one step later, when nothing reads them any more. Only what lies in a
/// buffer the next step writes (the step number, the condition, a scanned element) has to be copied when a body hands it on as a state. A state that is a list keeps the buffers of
/// its elements, whichever step made them, for as long as they are in it.
/// </remarks>
internal sealed class BodyRun
{
    private readonly OperatorRegistry _reg;
    private readonly OnnxOpContext _ctx;
    private readonly bool _canWait;
    private readonly Dictionary<string, Tensor> _outer = new(StringComparer.Ordinal);
    private readonly Dictionary<string, float[]> _outerValues = new(StringComparer.Ordinal);
    private readonly List<Tensor> _rewritten = new();                                    // buffers of ours that every step writes
    private readonly List<Tensor> _copies = new();                                       // buffers of ours that held such a value as a state
    private readonly List<(Tensor Tensor, Graph.GraphExecutor Owner)> _held = new();     // outputs of the body that are still needed
    private readonly Dictionary<string, OnnxValue> _outerLists;
    private readonly OnnxValue?[] _lists, _made;                                         // the body's inputs and, after a step, its outputs, where they are lists
    private readonly List<(MemoryBuffer1D<float, Stride1D.Dense> Buffer, Graph.GraphExecutor Owner)> _heldElements = new();       // what lists of the body lie in

    public OnnxGraphProto Body { get; }

    public BodyRun(OperatorRegistry reg, OnnxOpContext ctx, OnnxGraphProto body, bool canWait)
    {
        _reg = reg; _ctx = ctx; Body = body; _canWait = canWait;
        OuterScope.Add(ctx, body, _outer);
        if (ctx.ConstantValues != null)
            foreach (var name in _outer.Keys)
                if (ctx.ConstantValues.TryGetValue(name, out var v)) _outerValues[name] = v;
        _outerLists = SubgraphRunner.OuterLists(ctx, body, _outer.Keys);
        _lists = new OnnxValue?[body.Inputs.Count]; _made = new OnnxValue?[body.Outputs.Count];
    }

    /// <summary>The body's input <paramref name="input"/> is a list in the next step; anything else is none.</summary>
    public void SetList(int input, OnnxValue? value) => _lists[input] = ListValues.IsList(value) ? value : null;

    /// <summary>The list that is the body's input <paramref name="input"/> now, for the node's own outputs: elements that lie in the body's buffers are copied. Null: not a list.</summary>
    public OnnxValue? TakeList(int input)
        => _lists[input] is { } list ? ListValues.TakeOver(_ctx, list, new HashSet<MemoryBuffer>(_heldElements.Select(e => e.Buffer.Buffer), ReferenceEqualityComparer.Instance)) : null;

    public static OnnxGraphProto BodyOf(Dictionary<string, object> attrs, string op)
        => attrs.TryGetValue("body", out var b) && b is OnnxGraphProto body ? body : throw new InvalidOperationException($"{op} has no body.");

    /// <summary>A buffer for the body's input <paramref name="index"/>, written anew for every step. Without a shape: one value, a scalar unless the body says otherwise.</summary>
    public Tensor OwnInput(int index, int[]? shape = null)
    {
        var own = _ctx.Pool.Rent(shape ?? Body.Inputs[index].Shape.Select(_ => 1).ToArray());
        _rewritten.Add(own);
        return own;
    }

    /// <summary>Runs the body once. The outputs come in its order; they are valid until the step after the next <see cref="HandOn"/>.</summary>
    public async Task<Tensor[]> StepAsync(Tensor[] inputs, float[]?[] values)
    {
        var all = new Dictionary<string, Tensor>(_outer, StringComparer.Ordinal);
        var known = new Dictionary<string, float[]>(_outerValues, StringComparer.Ordinal);
        var lists = new Dictionary<string, OnnxValue>(_outerLists, StringComparer.Ordinal);
        for (int i = 0; i < inputs.Length; i++)
        {
            all[Body.Inputs[i].Name] = inputs[i];
            if (values[i] is { } v) known[Body.Inputs[i].Name] = v;
            if (_lists[i] is { } list) lists[Body.Inputs[i].Name] = list;
        }
        var (result, executor) = _canWait
            ? await SubgraphRunner.ExecuteWithExecutorAsync(_ctx, Body, all, known, lists)
            : SubgraphRunner.ExecuteWithExecutor(_ctx, Body, all, known, lists);
        if (result == null || executor == null) throw new InvalidOperationException($"The body '{Body.Name}' cannot run: the context has no operator registry.");
        var outputs = new Tensor[Body.Outputs.Count];
        for (int k = 0; k < outputs.Length; k++)
        {
            outputs[k] = result.TryGetValue(Body.Outputs[k].Name, out var t) ? t : throw new InvalidOperationException($"The body '{Body.Name}' did not give '{Body.Outputs[k].Name}'.");
            if (!_held.Exists(h => SameBuffer(h.Tensor, t))) _held.Add((t, executor));
        }
        var made = executor.TakeLists(forGood: true);
        for (int k = 0; k < _made.Length; k++) _made[k] = made?.Values.GetValueOrDefault(Body.Outputs[k].Name);
        if (made != null) foreach (var b in made.Buffers) _heldElements.Add((b, executor));
        return outputs;
    }

    /// <summary>
    /// The new states become the inputs of the next step. What neither they nor the step just run needs goes back to the body's pool: its next run may write it, behind everything
    /// that is queued by then. <paramref name="output"/> and <paramref name="input"/>: where the states begin among the body's outputs and inputs.
    /// </summary>
    public void HandOn(ReadOnlySpan<Tensor> states, Span<Tensor> inputs, int output, int input)
    {
        System.Array.Copy(_made, output, _lists, input, states.Length);
        var next = states.ToArray();
        for (int i = 0; i < next.Length; i++)
            if (_rewritten.Exists(t => SameBuffer(t, next[i]))) next[i] = Copy(next[i], next, inputs);
        next.CopyTo(inputs);
        Release(next);
    }

    /// <summary>The steps are over and their results are copied out.</summary>
    public void GiveBack() { System.Array.Clear(_lists); Release(Array.Empty<Tensor>()); }

    private void Release(Tensor[] except)
    {
        for (int i = _held.Count - 1; i >= 0; i--)
        {
            var (tensor, owner) = _held[i];
            if (Array.Exists(except, t => SameBuffer(t, tensor))) continue;
            // an input or an outer value that the body handed through is not the body's: its pool does not know it
            if (tensor.ElementCount > 0) owner.ReturnOutputs(new[] { tensor });
            _held.RemoveAt(i);
        }
        if (_heldElements.Count == 0) return;
        var needed = new HashSet<MemoryBuffer>(ReferenceEqualityComparer.Instance);
        foreach (var list in _lists) ListValues.AddBuffers(list, needed);
        for (int i = _heldElements.Count - 1; i >= 0; i--)
            if (!needed.Contains(_heldElements[i].Buffer.Buffer)) { _heldElements[i].Owner.Pool.ReturnScratch(_heldElements[i].Buffer); _heldElements.RemoveAt(i); }
    }

    private Tensor Copy(Tensor from, Tensor[] states, ReadOnlySpan<Tensor> inputs)
    {
        int n = from.ElementCount;
        Tensor? into = null;
        foreach (var c in _copies)
        {
            bool used = c.Data.Length < n || Array.Exists(states, t => SameBuffer(t, c));
            foreach (var t in inputs) used |= SameBuffer(t, c);
            if (!used) { into = new Tensor(c.Data, (int[])from.Shape.Clone()); break; }
        }
        if (into == null) _copies.Add(into = _ctx.Pool.Rent(from.Shape));
        if (n > 0) into.Data.SubView(0, n).CopyFrom(from.Data.SubView(0, n));
        return into;
    }

    private static bool SameBuffer(Tensor a, Tensor b) => ReferenceEquals(a, b) || (a.ElementCount > 0 && b.ElementCount > 0 && ReferenceEquals(((IArrayView)a.Data).Buffer, ((IArrayView)b.Data).Buffer));

    public void Upload(Tensor to, float[] values)
    {
        if (Graph.GraphExecutor.UseCaptureParamSlots) Kernels.CaptureParamArena.CaptureConstWrite(_reg.Accelerator, to.Data.SubView(0, values.Length), values);
        else to.Data.SubView(0, values.Length).CopyFromCPU(values);
    }

    /// <summary>
    /// What the condition is after a step, when the body leaves no choice: it hands on the one it got (torch and TensorFlow write Identity(condition)), or a constant. Nothing has to
    /// be read back then. Null: the body computes it.
    /// </summary>
    public bool? ConditionAfterStep()
    {
        string name = Body.Outputs[0].Name;
        while (Body.Nodes.FirstOrDefault(n => n.Outputs.Contains(name)) is { } node)
        {
            if (node.OpType == "Constant") return node.Attributes.FirstOrDefault(a => a.Name == "value")?.T is { } t ? t.ToFloatArray() is [var c] ? c != 0f : null : null;
            if (node.OpType != "Identity") return null;
            name = node.Inputs[0];
        }
        if (Body.Initializers.FirstOrDefault(i => i.Name == name) is { } init) return init.ToFloatArray() is [var v] ? v != 0f : null;
        return Body.Inputs.Count > 1 && Body.Inputs[1].Name == name ? true : null;
    }

    /// <summary>The value of the node's input <paramref name="index"/>; null when the node has none.</summary>
    public async Task<float?> ScalarAsync(int index) => await ValuesAsync(index) is { Length: > 0 } v ? v[0] : null;

    public async Task<float[]?> ValuesAsync(int index)
    {
        if (index >= _ctx.Inputs.Length || _ctx.Inputs[index] == null || (index < _ctx.InputNames.Length && _ctx.InputNames[index] == "")) return null;
        return (_canWait ? await OperatorInputReader.ReadAsync(_reg, _ctx, index) : OperatorInputReader.Read(_reg, _ctx, index))
            ?? throw new NotSupportedException($"Input {index} of this Loop or Scan has to be read from the device, which a browser cannot do in a blocking call: use GraphExecutor.RunAsync.");
    }

    public async Task<float> ReadScalarAsync(Tensor t)
    {
        using var staging = _reg.Accelerator.Allocate1D<float>(1);
        staging.View.CopyFrom(t.Data.SubView(0, 1));
        if (_canWait) return (await staging.CopyToHostAsync<float>(0, 1))[0];
        _reg.Accelerator.Synchronize();
        return staging.GetAsArray1D()[0];
    }
}

/// <summary>Tensors of one shape, one behind the other, as the first dimension of a new one. The buffer grows when more come than expected.</summary>
internal sealed class RowStack(OnnxOpContext ctx, double expected, int zeroRest = 0)
{
    private Tensor? _buffer;
    private int[]? _row;
    private int _count;

    public void Put(int index, Tensor row)
    {
        int size = row.ElementCount;
        if (_row == null) _row = (int[])row.Shape.Clone();
        else if (!_row.AsSpan().SequenceEqual(row.Shape))
            throw new InvalidOperationException($"The rows of a scan output must have one shape: [{string.Join(",", _row)}], then [{string.Join(",", row.Shape)}].");
        long need = Math.Max(index + 1L, expected <= 1024 ? (long)expected : 1) * size;
        if (need > int.MaxValue) throw new InvalidOperationException($"A scan output of {index + 1L} rows of {size} values is larger than a tensor can be.");
        if (size > 0 && (_buffer == null || _buffer.Data.Length < need))
        {
            var larger = ctx.Pool.Rent(new[] { (int)Math.Min(int.MaxValue, Math.Max(need, 2L * _count * size)) });
            if (zeroRest > 0) larger.Data.MemSetToZero();
            if (_buffer != null) larger.Data.SubView(0, _count * size).CopyFrom(_buffer.Data.SubView(0, _count * size));
            _buffer = larger;
        }
        if (size > 0) _buffer!.Data.SubView((long)index * size, size).CopyFrom(row.Data.SubView(0, size));
        _count = Math.Max(_count, index + 1);
    }

    /// <summary>[rows, a row's shape]. Without any row the declared shape says what one would have been (an unknown dimension: 0).</summary>
    public Tensor ToTensor(OnnxValueInfoProto declared)
    {
        int rows = Math.Max(_count, zeroRest);
        var shape = (_row ?? declared.Shape.Select(d => (int)(d.DimValue ?? 0)).ToArray()).Prepend(rows).ToArray();
        _buffer ??= ctx.Pool.Rent(new[] { Math.Max(1, TensorHelpers.ElementCount(shape)) });
        if (_row == null && TensorHelpers.ElementCount(shape) > 0) _buffer.Data.MemSetToZero();
        return new Tensor(_buffer.Data.SubView(0, Math.Max(1, TensorHelpers.ElementCount(shape))), shape);
    }
}
