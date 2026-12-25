using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>Attributes that hold lists of numbers, whatever a model file or its JSON form made of them.</summary>
internal static class AttributeLists
{
    internal static float[]? Floats(IReadOnlyDictionary<string, object> attrs, string name) => !attrs.TryGetValue(name, out var value) ? null : value switch
    {
        float[] f => f, double[] d => Array.ConvertAll(d, v => (float)v), long[] l => Array.ConvertAll(l, v => (float)v), int[] i => Array.ConvertAll(i, v => (float)v),
        IConvertible one => new[] { Convert.ToSingle(one) }, _ => null,      // a list of one value in a tensor
    };

    internal static int[]? Ints(IReadOnlyDictionary<string, object> attrs, string name) => Floats(attrs, name) is not { } f ? null : attrs[name] is long[] l ? Array.ConvertAll(l, v => checked((int)v)) : Array.ConvertAll(f, v => (int)v);
}

/// <summary>ai.onnx.ml ArrayFeatureExtractor: the columns that the second input names, in its order.</summary>
public class ArrayFeatureExtractorOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "ArrayFeatureExtractor";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int count = TensorHelpers.ElementCount(inputs[1]);
        return new[] { inputs[0].Length < 2 ? new[] { 1, count } : inputs[0][..^1].Append(count).ToArray() };
    }

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; int columns = x.Shape.Length == 0 ? 1 : x.Shape[^1];
        OutputShape.Set(ctx, 0, InferOutputShapes(new[] { x.Shape, ctx.Inputs[1].Shape }, ctx.Attributes)[0]);
        if (ctx.Outputs[0].ElementCount > 0) reg.Gather.GatherGenericFloat(x.Data, ctx.Inputs[1].Data, ctx.Outputs[0].Data, ctx.Inputs[1].ElementCount, 1, x.ElementCount / columns, columns);
    }
}

/// <summary>ai.onnx.ml TreeEnsemble (opset 5): decision trees whose leaves each add a weight to one target.</summary>
public class TreeEnsembleOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "TreeEnsemble";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { new[] { inputs[0].Length > 1 ? inputs[0][0] : 1, attrs.TryGetValue("n_targets", out var n) ? Convert.ToInt32(n) : 1 } };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; int rows = x.Shape.Length > 1 ? x.Shape[0] : 1, targets = ctx.GetInt("n_targets", 1), combine = ctx.GetInt("aggregate_function", 1), after = ctx.GetInt("post_transform");
        if (combine is < 0 or > 3 || after is < 0 or > 2) throw new NotSupportedException($"TreeEnsemble: aggregate_function {combine}, post_transform {after}");
        OutputShape.Set(ctx, 0, new[] { rows, targets });
        var (nodes, values, forest) = Tables(ctx.Attributes);
        forest.Features = x.Shape[^1]; forest.Targets = targets; forest.Combine = combine; forest.Start = combine == 2 ? float.MaxValue : combine == 3 ? float.MinValue : 0f;
        reg.Trees.Walk(x.Data, reg.IntParamsView(nodes), reg.ParamsView(values), ctx.Outputs[0].Data, rows, forest);
        if (after == 1) reg.Softmax.Forward(ctx.Outputs[0].Data, rows, targets);
        else if (after == 2)
        {
            var before = ctx.Pool.Rent(new[] { rows, targets });
            AttentionParts.Copy(ctx.Outputs[0], before);
            reg.Activations.Sigmoid(before.Data, ctx.Outputs[0].Data, rows * targets);
        }
    }

    /// <summary>The tables the kernel walks: roots, nodes and leaf targets; splits, leaf weights and set members.</summary>
    private static (int[] Nodes, float[] Values, TreeKernels.Forest Forest) Tables(Dictionary<string, object> attrs)
    {
        int[] Ints(string name) => AttributeLists.Ints(attrs, name) ?? throw new InvalidOperationException($"TreeEnsemble has no {name}");
        int[] roots = Ints("tree_roots"), features = Ints("nodes_featureids"), modes = Ints("nodes_modes"), yes = Ints("nodes_truenodeids"), no = Ints("nodes_falsenodeids"), yesLeaf = Ints("nodes_trueleafs"), noLeaf = Ints("nodes_falseleafs"),
            leafTargets = Ints("leaf_targetids"); int[]? missing = AttributeLists.Ints(attrs, "nodes_missing_value_tracks_true");
        float[] splits = AttributeLists.Floats(attrs, "nodes_splits") ?? throw new InvalidOperationException("TreeEnsemble has no nodes_splits"), weights = AttributeLists.Floats(attrs, "leaf_weights") ?? throw new InvalidOperationException("TreeEnsemble has no leaf_weights"),
            members = AttributeLists.Floats(attrs, "membership_values") ?? Array.Empty<float>();
        int count = features.Length;
        if (new[] { modes.Length, yes.Length, no.Length, yesLeaf.Length, noLeaf.Length, splits.Length }.Any(n => n != count) || leafTargets.Length != weights.Length || missing != null && missing.Length != count)
            throw new InvalidOperationException("TreeEnsemble: its lists of nodes or leaves differ in length");
        int Next(int id, int leaf)
        {
            if (id < 0 || id >= (leaf != 0 ? weights.Length : count)) throw new InvalidOperationException($"TreeEnsemble: there is no {(leaf != 0 ? "leaf" : "node")} {id}");
            return leaf != 0 ? -1 - id : id;
        }

        var table = new List<int>();
        // a tree of a single leaf is a node both of whose ways lead to it
        foreach (int root in roots) table.Add(Next(root, 0));
        for (int n = 0; n < count; n++) table.AddRange(new[] { features[n], modes[n], Next(yes[n], yesLeaf[n]), Next(no[n], noLeaf[n]), 0, 0, missing?[n] ?? 0 });
        // The sets of the "is one of" nodes follow one another in the order in which the trees are walked, true side first, each with a NaN behind it
        int member = 0, depth = 0;
        var onTheWay = new HashSet<int>();
        var open = new Stack<(int Node, int Depth, bool Leaving)>();
        foreach (int root in roots)
        {
            open.Push((root, 1, false));
            while (open.TryPop(out var at))
            {
                if (at.Leaving) { onTheWay.Remove(at.Node); continue; }
                if (!onTheWay.Add(at.Node)) throw new InvalidOperationException($"TreeEnsemble: node {at.Node} leads back to itself");
                depth = Math.Max(depth, at.Depth);
                int entry = roots.Length + at.Node * TreeKernels.NodeInts;
                if (modes[at.Node] == 6)
                {
                    int first = member;
                    while (member < members.Length && !float.IsNaN(members[member])) member++;
                    if (member >= members.Length) throw new InvalidOperationException("TreeEnsemble: membership_values has too few sets");
                    table[entry + 4] = first; table[entry + 5] = member++ - first;
                }
                open.Push((at.Node, at.Depth, true));
                if (noLeaf[at.Node] == 0) open.Push((no[at.Node], at.Depth + 1, false));
                if (yesLeaf[at.Node] == 0) open.Push((yes[at.Node], at.Depth + 1, false));
            }
        }
        int targetsAt = table.Count;
        table.AddRange(leafTargets);
        return (table.ToArray(), splits.Concat(weights).Concat(members).ToArray(), new TreeKernels.Forest { Trees = roots.Length, LeafTargets = targetsAt, LeafWeights = count, Members = count + weights.Length, Depth = depth });
    }
}

/// <summary>ONNX TfIdfVectorizer: how often each of the given runs of whole numbers or words (n-grams), also with gaps, occurs in a row, with a weight each if there are any. Counted on the host.</summary>
public class TfIdfVectorizerOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => "TfIdfVectorizer";

    private static int Columns(Dictionary<string, object> attrs) => (AttributeLists.Ints(attrs, "ngram_indexes") ?? throw new InvalidOperationException("TfIdfVectorizer has no ngram_indexes")).Max() + 1;

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0].Length > 1 ? new[] { inputs[0][0], Columns(attrs) } : new[] { Columns(attrs) } };

    private static readonly (int, string)[] Wanted = { (0, "X") };

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx) => Run(ctx, ctx.TryGetHostInput(0) == null ? OperatorInputReader.ReadGiven(reg, ctx, OpType, Wanted)[0] : null);

    /// <inheritdoc/>
    public async Task ExecuteAsync(OnnxOpContext ctx) => Run(ctx, ctx.TryGetHostInput(0) == null ? (await OperatorInputReader.ReadGivenAsync(reg, ctx, OpType, Wanted))[0] : null);

    /// <summary>A place in the tree of n-grams: what may follow, and the output column if one ends here (-1: none does).</summary>
    private sealed class Gram
    {
        public readonly Dictionary<long, Gram> Next = new();
        public int Entry = -1;
    }

    private void Run(OnnxOpContext ctx, float[]? numbers)
    {
        var attrs = ctx.Attributes;
        // Words are numbered in the order in which the pool first names them; a word it does not know can end no n-gram
        var words = attrs.TryGetValue("pool_strings", out var pool) && pool is string[] { Length: > 0 } given ? given : null;
        var numbered = new Dictionary<string, long>(StringComparer.Ordinal);
        long[] grams = words != null ? Array.ConvertAll(words, w => { numbered.TryAdd(w, numbered.Count); return numbered[w]; }) : attrs.TryGetValue("pool_int64s", out var ints) ? (long[])ints : Array.Empty<long>();
        long[] items = numbers != null ? Array.ConvertAll(numbers, v => (long)v)
            : ctx.TryGetHostInput(0) is { } host ? (host.Kind == OnnxValueKind.Sequence ? host.AsSequence().Select(v => v.AsString()) : new[] { host.AsString() }).Select(w => numbered.GetValueOrDefault(w, -1)).ToArray() : Array.Empty<long>();

        int shortest = ctx.GetInt("min_gram_length"), longest = ctx.GetInt("max_gram_length"), gaps = ctx.GetInt("max_skip_count"), columns = Columns(attrs); string mode = ctx.GetString("mode");
        int[] starts = AttributeLists.Ints(attrs, "ngram_counts") ?? Array.Empty<int>(), indexes = AttributeLists.Ints(attrs, "ngram_indexes")!; var weights = AttributeLists.Floats(attrs, "weights");
        if (mode is not ("TF" or "IDF" or "TFIDF") || shortest < 1 || longest < shortest) throw new InvalidOperationException($"TfIdfVectorizer: mode '{mode}', n-grams of {shortest} to {longest}");
        var root = new Gram(); int entry = 0;
        for (int size = 1; size <= starts.Length; size++)
        {
            int end = size < starts.Length ? starts[size] : grams.Length;
            for (int at = starts[size - 1]; at + size <= end; at += size, entry++)
            {
                if (size < shortest || size > longest) continue;
                var gram = root;
                for (int k = 0; k < size; k++) { if (!gram.Next.TryGetValue(grams[at + k], out var next)) gram.Next[grams[at + k]] = next = new Gram(); gram = next; }
                gram.Entry = entry;
            }
        }

        var shape = ctx.Inputs[0]?.Shape is { } s && TensorHelpers.ElementCount(s) == items.Length ? s : new[] { items.Length };
        if (shape.Length > 2) throw new InvalidOperationException($"TfIdfVectorizer: an input of {shape.Length} dimensions");
        int rows = shape.Length == 2 ? shape[0] : 1, length = rows > 0 ? items.Length / rows : 0; var result = new float[rows * columns];
        for (int row = 0; row < rows; row++)
            for (int step = 1; step <= gaps + 1; step++)
                for (int first = 0; first < length; first++)
                {
                    var gram = root;
                    for (int size = 1, at = first; size <= longest && at < length; size++, at += step)
                    {
                        if (!gram.Next.TryGetValue(items[row * length + at], out gram!)) break;
                        if (gram.Entry >= 0 && (size > 1 || step == 1)) result[row * columns + indexes[gram.Entry]]++;      // one item has no gaps: it is counted once
                    }
                }
        if (mode != "TF")
            for (int i = 0; i < result.Length; i++)
            {
                float weight = weights is { Length: > 0 } ? weights[i % columns] : 1f;
                result[i] = mode == "IDF" ? result[i] > 0 ? weight : 0f : weight * result[i];
            }
        OutputShape.Set(ctx, 0, shape.Length == 2 ? new[] { rows, columns } : new[] { columns });
        if (Graph.GraphExecutor.UseCaptureParamSlots) CaptureParamArena.CaptureConstWrite(reg.Accelerator, ctx.Outputs[0].Data.SubView(0, result.Length), result);
        else if (result.Length > 0) ctx.Outputs[0].Data.SubView(0, result.Length).CopyFromCPU(result);
    }
}
