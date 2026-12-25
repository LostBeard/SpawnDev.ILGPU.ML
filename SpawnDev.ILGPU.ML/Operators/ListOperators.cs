using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Onnx;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// An operator that gives a list (an ONNX sequence or optional). The list itself lies in <see cref="OnnxOpContext.HostValues"/>; the tensor in its place among the outputs only
/// stands in for it: one value, which nobody writes or reads. The shape such an operator infers is the one of the list's elements, for whoever takes one out.
/// </summary>
internal interface IGivesLists { }

/// <summary>The outputs of a run that are lists, and the buffers of their elements: they belong to whoever takes them, who gives them back with <c>GraphExecutor.ReturnLists</c>.</summary>
internal sealed class ListOutputs
{
    public readonly Dictionary<string, OnnxValue> Values = new(StringComparer.Ordinal);
    public readonly List<MemoryBuffer1D<float, Stride1D.Dense>> Buffers = new();

    public HashSet<MemoryBuffer> BufferSet() => new(Buffers.Select(b => b.Buffer), ReferenceEqualityComparer.Instance);
}

/// <summary>
/// The tensors in a list. An operator that puts a tensor into a list copies it: the tensor's own buffer is lent out again when its last ordinary reader has run, and the list may be
/// read much later. A buffer made for a list has no name in the pool; the run keeps it until its end (<c>GraphExecutor</c>), so that lists made from this one can share its elements.
/// </summary>
internal static class ListValues
{
    public static bool IsList(OnnxValue? value) => value is { Kind: not OnnxValueKind.Tensor };

    /// <summary>The value for a list: a tensor in a buffer of its own; the elements of a list belong to the run already.</summary>
    public static OnnxValue Own(OnnxOpContext ctx, OnnxValue value) => value.Tensor is { } t ? OnnxValue.FromTensor(Copy(ctx, t)) : value;

    /// <summary>A list that comes out of a body: its elements that lie in the body's buffers (<paramref name="from"/>) are copied, the others are this run's own.</summary>
    public static OnnxValue TakeOver(OnnxOpContext ctx, OnnxValue value, HashSet<MemoryBuffer> from) => value.Kind switch
    {
        OnnxValueKind.Tensor => from.Contains(BufferOf(value.Tensor!)) ? OnnxValue.FromTensor(Copy(ctx, value.Tensor!)) : value,
        OnnxValueKind.Sequence => OnnxValue.FromSequence(value.Sequence!.Select(v => TakeOver(ctx, v, from)).ToArray()),
        OnnxValueKind.Optional when value.OptionalValue != null => OnnxValue.FromOptional(TakeOver(ctx, value.OptionalValue, from)),
        _ => value,
    };

    /// <summary>Adds the buffers of all tensors in <paramref name="value"/>.</summary>
    public static void AddBuffers(OnnxValue? value, HashSet<MemoryBuffer> to)
    {
        if (value == null) return;
        if (value.Tensor != null) to.Add(BufferOf(value.Tensor));
        if (value.Sequence != null) foreach (var item in value.Sequence) AddBuffers(item, to);
        AddBuffers(value.OptionalValue, to);
    }

    /// <summary>The shape a compiler can expect of an element: that of the first tensor in the list; one value when there is none.</summary>
    public static int[] ElementShape(OnnxValue list) => First(list) is { Shape.Length: > 0 } t ? (int[])t.Shape.Clone() : new[] { 1 };

    private static Tensor? First(OnnxValue? value) => value == null ? null : value.Tensor ?? First(value.OptionalValue) ?? value.Sequence?.Select(First).FirstOrDefault(t => t != null);

    private static MemoryBuffer BufferOf(Tensor t) => ((IArrayView)t.Data).Buffer;

    private static Tensor Copy(OnnxOpContext ctx, Tensor from)
    {
        var own = ctx.Pool.Rent((int[])from.Shape.Clone());
        int n = from.ElementCount;
        if (n > 0) own.Data.SubView(0, n).CopyFrom(from.Data.SubView(0, n));
        return own;
    }

    /// <summary>Writes an element into the node's output 0, which takes its shape: which element it is, only the run knows.</summary>
    public static void Give(OnnxOpContext ctx, OnnxValue element)
    {
        if (element.Tensor is not { } t) { ctx.SetHostOutput(0, element); return; }
        OutputShape.Set(ctx, 0, (int[])t.Shape.Clone());
        int n = t.ElementCount;
        if (n > 0) ctx.Outputs[0].Data.SubView(0, n).CopyFrom(t.Data.SubView(0, n));
    }

    /// <summary>The place that input <paramref name="index"/> names, counted from the end when it is negative; <paramref name="otherwise"/> when the node has no such input.</summary>
    public static int Place(OperatorRegistry reg, OnnxOpContext ctx, int index, int count, int last, int otherwise)
    {
        if (index >= ctx.Inputs.Length || ctx.Inputs[index] == null || (index < ctx.InputNames.Length && string.IsNullOrEmpty(ctx.InputNames[index]))) return otherwise;
        int given = (int)OperatorInputReader.Require(reg, ctx, index, ctx.OpType, "position")[0], place = given < 0 ? given + count : given;
        return place >= 0 && place <= last ? place : throw new ArgumentOutOfRangeException("position", $"{ctx.OpType}: place {given} in a list of {count}");
    }

    public static int[] ShapeOr1(int[][] inputs, int index) => index < inputs.Length && inputs[index].Length > 0 ? inputs[index] : new[] { 1 };
}

public class SequenceConstructOperator(OperatorRegistry reg) : IOnnxOperator, IGivesLists
{
    public string OpType => "SequenceConstruct";
    public int[][] InferOutputShapes(int[][] i, Dictionary<string, object> a) => new[] { ListValues.ShapeOr1(i, 0) };
    public void Execute(OnnxOpContext ctx)
        => ctx.SetHostOutput(0, OnnxValue.FromSequence(Enumerable.Range(0, ctx.Inputs.Length).Select(i => ListValues.Own(ctx, ctx.GetInputValue(i))).ToArray()));
}

public class SequenceEmptyOperator(OperatorRegistry reg) : IOnnxOperator, IGivesLists
{
    public string OpType => "SequenceEmpty";
    public int[][] InferOutputShapes(int[][] i, Dictionary<string, object> a) => new[] { new[] { 1 } };
    public void Execute(OnnxOpContext ctx) => ctx.SetHostOutput(0, OnnxValue.EmptySequence());
}

public class SequenceAtOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "SequenceAt";
    public int[][] InferOutputShapes(int[][] i, Dictionary<string, object> a) => new[] { ListValues.ShapeOr1(i, 0) };
    public void Execute(OnnxOpContext ctx)
    {
        var list = ctx.GetInputValue(0).AsSequence();
        ListValues.Give(ctx, list[ListValues.Place(reg, ctx, 1, list.Count, list.Count - 1, 0)]);
    }
}

public class SequenceInsertOperator(OperatorRegistry reg) : IOnnxOperator, IGivesLists
{
    public string OpType => "SequenceInsert";
    public int[][] InferOutputShapes(int[][] i, Dictionary<string, object> a) => new[] { ListValues.ShapeOr1(i, 1) };
    public void Execute(OnnxOpContext ctx)
    {
        var list = ctx.GetInputValue(0).AsSequence().ToList();
        list.Insert(ListValues.Place(reg, ctx, 2, list.Count, list.Count, list.Count), ListValues.Own(ctx, ctx.GetInputValue(1)));
        ctx.SetHostOutput(0, OnnxValue.FromSequence(list));
    }
}

public class SequenceEraseOperator(OperatorRegistry reg) : IOnnxOperator, IGivesLists
{
    public string OpType => "SequenceErase";
    public int[][] InferOutputShapes(int[][] i, Dictionary<string, object> a) => new[] { ListValues.ShapeOr1(i, 0) };
    public void Execute(OnnxOpContext ctx)
    {
        var list = ctx.GetInputValue(0).AsSequence().ToList();
        list.RemoveAt(ListValues.Place(reg, ctx, 1, list.Count, list.Count - 1, list.Count - 1));
        ctx.SetHostOutput(0, OnnxValue.FromSequence(list));
    }
}

public class SequenceLengthOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "SequenceLength";
    public int[][] InferOutputShapes(int[][] i, Dictionary<string, object> a) => new[] { System.Array.Empty<int>() };
    public void Execute(OnnxOpContext ctx) => ctx.Outputs[0].Data.SubView(0, 1).CopyFromCPU(new[] { (float)ctx.GetInputValue(0).AsSequence().Count });
}

/// <summary>
/// SequenceMap (ONNX 17): the body runs once for each element of the first list. Further inputs are lists too, of which it gets the element at the same place, or tensors, which it gets
/// whole every time. Every output of the body makes a list.
/// </summary>
public class SequenceMapOperator(OperatorRegistry reg) : IOnnxOperator, IGivesLists
{
    public string OpType => "SequenceMap";

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => BodyRun.BodyOf(attrs, OpType).Outputs.Select(o => SubgraphShapes.Predicted(o, out bool isKnown) is var shape && isKnown && shape.Length > 0 ? shape : ListValues.ShapeOr1(inputs, 0)).ToArray();

    public void Execute(OnnxOpContext ctx) => RunAsync(ctx, false).GetAwaiter().GetResult();   // nothing is awaited: every read is a blocking one
    public Task ExecuteAsync(OnnxOpContext ctx) => RunAsync(ctx, true);

    private async Task RunAsync(OnnxOpContext ctx, bool canWait)
    {
        var run = new BodyRun(reg, ctx, BodyRun.BodyOf(ctx.Attributes, OpType), canWait);
        var given = Enumerable.Range(0, ctx.Inputs.Length).Select(ctx.GetInputValue).ToArray();
        int steps = given[0].AsSequence().Count;
        if (run.Body.Inputs.Count != given.Length) throw new InvalidOperationException($"SequenceMap: {given.Length} inputs, but its body has {run.Body.Inputs.Count}");
        if (given.Any(v => v.Kind == OnnxValueKind.Sequence && v.AsSequence().Count != steps)) throw new InvalidOperationException($"SequenceMap: its lists must have the length of the first one, {steps}");
        var made = run.Body.Outputs.Select(_ => new List<OnnxValue>(steps)).ToArray();
        for (int step = 0; step < steps; step++)
        {
            var inputs = given.Select(v => (v.Kind == OnnxValueKind.Sequence ? v.AsSequence()[step] : v).AsTensor()).ToArray();
            var outputs = await run.StepAsync(inputs, given.Select((v, i) => v.Kind == OnnxValueKind.Tensor ? ctx.TryGetInputValues(i) : null).ToArray());
            for (int k = 0; k < outputs.Length; k++) made[k].Add(ListValues.Own(ctx, OnnxValue.FromTensor(outputs[k])));
            run.GiveBack();
        }
        for (int k = 0; k < made.Length && k < ctx.Outputs.Length; k++) ctx.SetHostOutput(k, OnnxValue.FromSequence(made[k]));
    }
}

/// <summary>ConcatFromSequence (ONNX 11): the tensors of a list one behind the other along an axis, or (new_axis = 1) stacked along a new one.</summary>
public class ConcatFromSequenceOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "ConcatFromSequence";

    public int[][] InferOutputShapes(int[][] i, Dictionary<string, object> a)
    {
        var shape = ListValues.ShapeOr1(i, 0).ToList();                      // how many there are, and so how long the axis becomes, only the run knows
        bool stack = a.TryGetValue("new_axis", out var n) && Convert.ToInt32(n) == 1;
        int axis = a.TryGetValue("axis", out var x) ? Convert.ToInt32(x) : 0, rank = shape.Count + (stack ? 1 : 0);
        if (axis < 0) axis += rank;
        if (stack && axis >= 0 && axis < rank) shape.Insert(axis, 1);
        return new[] { shape.ToArray() };
    }

    public void Execute(OnnxOpContext ctx)
    {
        var parts = ctx.GetInputValue(0).AsSequence().Select(v => v.AsTensor()).ToArray();
        if (parts.Length == 0) throw new InvalidOperationException("ConcatFromSequence: the list is empty");
        bool stack = ctx.GetInt("new_axis") == 1;
        int rank = parts[0].Shape.Length + (stack ? 1 : 0), given = ctx.GetInt("axis"), axis = given < 0 ? given + rank : given;
        if (axis < 0 || axis >= rank) throw new InvalidOperationException($"ConcatFromSequence: axis {given} of {rank}");
        var shapes = parts.Select(p => { var s = p.Shape.ToList(); if (stack) s.Insert(axis, 1); return s.ToArray(); }).ToArray();
        var shape = (int[])shapes[0].Clone();
        shape[axis] = shapes.Sum(s => s.Length == rank ? s[axis] : 0);
        if (shapes.FirstOrDefault(s => s.Length != rank || s.Where((d, i) => i != axis && d != shape[i]).Any() || (stack && s[axis] != 1)) is { } other)
            throw new InvalidOperationException($"ConcatFromSequence: [{string.Join(",", other)}] does not fit [{string.Join(",", shapes[0])}] along axis {axis}");
        OutputShape.Set(ctx, 0, shape);
        int outer = TensorHelpers.ElementCount(shape[..axis]), inner = TensorHelpers.ElementCount(shape[(axis + 1)..]), at = 0;
        for (int p = 0; p < parts.Length; p++)
        {
            int block = shapes[p][axis] * inner;
            reg.Concat.BlockCopy(parts[p].Data, ctx.Outputs[0].Data, outer, block, block, 0, shape[axis] * inner, at);
            at += block;
        }
    }
}

/// <summary>SplitToSequence (ONNX 11): a tensor cut along an axis into a list: into pieces of the given sizes, of one given size (the last may be smaller), or of size 1.</summary>
public class SplitToSequenceOperator(OperatorRegistry reg) : IOnnxOperator, IGivesLists
{
    public string OpType => "SplitToSequence";

    public int[][] InferOutputShapes(int[][] i, Dictionary<string, object> a)
    {
        var piece = ListValues.ShapeOr1(i, 0).ToList();
        int axis = a.TryGetValue("axis", out var x) ? Convert.ToInt32(x) : 0;
        if (axis < 0) axis += piece.Count;
        if (axis < 0 || axis >= piece.Count) return new[] { piece.ToArray() };
        if (i.Length == 1) { if (a.TryGetValue("keepdims", out var k) && Convert.ToInt32(k) == 0) piece.RemoveAt(axis); else piece[axis] = 1; }
        else if (i[1].Length == 1 && i[1][0] > 1) piece[axis] = (piece[axis] + i[1][0] - 1) / i[1][0];
        return new[] { piece.Count > 0 ? piece.ToArray() : new[] { 1 } };
    }

    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; int rank = x.Shape.Length, given = ctx.GetInt("axis"), axis = given < 0 ? given + rank : given;
        if (axis < 0 || axis >= rank) throw new InvalidOperationException($"SplitToSequence: axis {given} of [{string.Join(",", x.Shape)}]");
        int dim = x.Shape[axis];
        var asked = OperatorInputReader.ReadGiven(reg, ctx, OpType, (1, "split"))[0];
        int[] sizes;
        if (asked == null) { sizes = new int[dim]; System.Array.Fill(sizes, 1); }
        else if (asked.Length > 1 || asked[0] == dim) sizes = System.Array.ConvertAll(asked, s => (int)s);
        else
        {
            int size = (int)asked[0];
            if (size <= 0) throw new InvalidOperationException($"SplitToSequence: pieces of size {size}");
            sizes = Enumerable.Range(0, (dim + size - 1) / size).Select(k => Math.Min(size, dim - k * size)).ToArray();
        }
        if (sizes.Sum() != dim || sizes.Any(s => s < 0)) throw new InvalidOperationException($"SplitToSequence: pieces of {string.Join(", ", sizes)} from an axis of {dim}");
        bool drop = asked == null && ctx.GetInt("keepdims", 1) == 0;
        int outer = TensorHelpers.ElementCount(x.Shape[..axis]), inner = TensorHelpers.ElementCount(x.Shape[(axis + 1)..]), at = 0;
        var pieces = new OnnxValue[sizes.Length];
        for (int k = 0; k < sizes.Length; k++)
        {
            var shape = x.Shape.ToList();
            if (drop) shape.RemoveAt(axis); else shape[axis] = sizes[k];
            var piece = ctx.Pool.Rent(shape.ToArray());
            int block = sizes[k] * inner;
            reg.Concat.BlockCopy(x.Data, piece.Data, outer, block, dim * inner, at, block, 0);
            at += block;
            pieces[k] = OnnxValue.FromTensor(piece);
        }
        ctx.SetHostOutput(0, OnnxValue.FromSequence(pieces));
    }
}

public class OptionalOperator(OperatorRegistry reg) : IOnnxOperator, IGivesLists
{
    public string OpType => "Optional";
    public int[][] InferOutputShapes(int[][] i, Dictionary<string, object> a) => new[] { ListValues.ShapeOr1(i, 0) };
    public void Execute(OnnxOpContext ctx)
        => ctx.SetHostOutput(0, ctx.Inputs.Length == 0 || ctx.Inputs[0] == null ? OnnxValue.EmptyOptional() : OnnxValue.FromOptional(ListValues.Own(ctx, ctx.GetInputValue(0))));
}

public class OptionalGetElementOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "OptionalGetElement";
    public int[][] InferOutputShapes(int[][] i, Dictionary<string, object> a) => new[] { ListValues.ShapeOr1(i, 0) };
    public void Execute(OnnxOpContext ctx)
    {
        var value = ctx.GetInputValue(0);                                    // since opset 18 a tensor or a sequence that is not optional passes through as it is
        ListValues.Give(ctx, value.Kind != OnnxValueKind.Optional ? value : value.OptionalValue ?? throw new InvalidOperationException("OptionalGetElement: the optional is empty"));
    }
}

public class OptionalHasElementOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "OptionalHasElement";
    public int[][] InferOutputShapes(int[][] i, Dictionary<string, object> a) => new[] { System.Array.Empty<int>() };
    public void Execute(OnnxOpContext ctx)
    {
        bool has = ctx.InputNames.Length > 0 && !string.IsNullOrEmpty(ctx.InputNames[0]) && ctx.GetInputValue(0) is var v && (v.Kind != OnnxValueKind.Optional || v.OptionalHasValue);
        ctx.Outputs[0].Data.SubView(0, 1).CopyFromCPU(new[] { has ? 1f : 0f });
    }
}
