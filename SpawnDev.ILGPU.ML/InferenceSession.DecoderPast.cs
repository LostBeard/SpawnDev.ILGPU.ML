using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML;

public partial class InferenceSession
{
    /// <summary>The branch input of Optimum's merged decoders: false = the prompt's decoder, true = the one that takes past keys and values.</summary>
    internal const string UseCacheBranch = "use_cache_branch";
    internal const string PastPrefix = "past_key_values.", PresentPrefix = "present.";
    private const string PositionsInput = "position_ids", MaskInput = "attention_mask", DecodePositions = "spawndev::positions";

    private ModelGraph? _pastGraph;       // _recompileGraph with the positions as an input: compiled for the runs that pass them

    /// <summary>Whether this graph is a decoder that can be given past keys and values (<c>past_key_values.*</c> in, <c>present.*</c> out).</summary>
    internal bool TakesPast => _recompileGraph != null && _recompileGraph.Inputs.Any(i => i.Name.StartsWith(PastPrefix, StringComparison.Ordinal))
        && _recompileGraph.Outputs.Any(o => o.Name.StartsWith(PresentPrefix, StringComparison.Ordinal)) && BranchInputs.All(b => b == UseCacheBranch);

    /// <summary>The past keys or values of one layer: the input, the output that continues it, heads and values a head.</summary>
    internal readonly record struct PastTensor(string Past, string Present, int Heads, int Dim);

    /// <summary>
    /// A decoder's inputs. <see cref="FixedSize"/>: the past may have a fixed size with unused rows in it, which the mask hides, so every token runs the same graph with
    /// the same shapes. Not so when a token's position comes from the size of the past in a way that cannot be replaced. <see cref="PositionRank"/>: positions are
    /// asked for as [n] or as [1, n]. <see cref="MaxPositions"/>: the rows of the table of positions, or <see cref="int.MaxValue"/>.
    /// </summary>
    internal sealed record PastLayout(bool FixedSize, string Ids, string? Mask, string? Positions, int PositionRank, int MaxPositions, PastTensor[] Tensors);

    /// <summary>What a decoder that takes past keys and values wants to be given; null for any other graph, and for one with an input this library does not know.</summary>
    /// <remarks>
    /// Newer exports take <c>position_ids</c>. Older ones of GPT-2 count from the length of the past inside the graph (a <c>Range</c>, which goes nowhere but into the
    /// table of position embeddings); that node is replaced by an input here. A decoder with neither (ALiBi, OPT) is left alone: what it does with the past's length
    /// is not known.
    /// </remarks>
    internal PastLayout? GetPastLayout()
    {
        if (!TakesPast) return null;
        var graph = _recompileGraph!;
        var tensors = new List<PastTensor>(); string? ids = null, positions = null; bool mask = false;
        foreach (var input in graph.Inputs)
        {
            if (graph.Initializers.ContainsKey(input.Name) || BranchInputs.Contains(input.Name)) continue;
            if (input.Name.StartsWith(PastPrefix, StringComparison.Ordinal))
            {
                var present = PresentPrefix + input.Name[PastPrefix.Length..];
                if (input.Shape.Length != 4 || input.Shape[1] < 1 || input.Shape[3] < 2 || graph.Outputs.All(o => o.Name != present)) return null;
                tensors.Add(new PastTensor(input.Name, present, input.Shape[1], input.Shape[3]));
            }
            else if (input.Name == MaskInput) mask = true;
            else if (input.Name == PositionsInput) positions = input.Name;
            else if (ids == null) ids = input.Name;
            else return null;                                            // an input nobody here knows (an encoder's states, a count of logits)
        }
        if (ids == null || tensors.Count == 0) return null;
        int max = positions != null ? PositionTableRows(graph, positions) ?? int.MaxValue : 0;
        bool fixedSize = mask && positions != null;
        if (mask && positions == null)
        {
            var past = tensors.Select(t => t.Past).ToHashSet(StringComparer.Ordinal);
            var ranges = graph.Nodes.Where(n => n.OpType == "Range" && Reads(graph, n, past)).ToList();
            if (ranges.Count == 1 && PositionTableRows(graph, ranges[0].Outputs[0]) is int rows)
            {
                positions = DecodePositions; max = rows; fixedSize = true;
                _pastGraph ??= new ModelGraph
                {
                    Name = graph.Name, Outputs = graph.Outputs, Initializers = graph.Initializers, InitializerDataTypes = graph.InitializerDataTypes, ScalarTensorNames = graph.ScalarTensorNames,
                    Inputs = graph.Inputs.Append(new GraphValueInfo { Name = positions, Shape = new[] { 1 } }).ToList(),
                    Nodes = graph.Nodes.Select(n => n != ranges[0] ? n : new GraphNode { OpType = "Identity", Inputs = new() { positions }, Outputs = new() { n.Outputs[0] } }).ToList(),
                };
            }
        }
        return new PastLayout(fixedSize, ids, mask ? MaskInput : null, positions, positions == DecodePositions ? 1 : 2, max > 0 ? max : int.MaxValue, tensors.ToArray());
    }

    // The rows of the position table that `name` is the index of; null unless every use of it ends there.
    private static int? PositionTableRows(ModelGraph graph, string name)
    {
        int? rows = null; var todo = new Stack<string>(); todo.Push(name);
        while (todo.Count > 0)
        {
            var at = todo.Pop(); bool used = false;
            foreach (var n in graph.Nodes)
                for (int i = 0; i < n.Inputs.Count; i++)
                {
                    if (n.Inputs[i] != at) continue;
                    used = true;
                    if (i == 0 && n.OpType is "Unsqueeze" or "Reshape" or "Identity" or "Cast" or "Squeeze") todo.Push(n.Outputs[0]);
                    else if (i == 1 && n.OpType == "Gather" && graph.Initializers.TryGetValue(n.Inputs[0], out var table) && table.Length == 2) rows = Math.Min(rows ?? int.MaxValue, table[0]);
                    else return null;
                }
            if (!used) return null;
        }
        return rows;
    }

    // Whether a node's inputs come from one of `names`, however far back: a merged graph also holds the prompt's decoder, whose positions start at 0.
    private static bool Reads(ModelGraph graph, GraphNode node, HashSet<string> names)
    {
        var from = new Dictionary<string, GraphNode>(StringComparer.Ordinal);
        foreach (var n in graph.Nodes) foreach (var o in n.Outputs) if (!string.IsNullOrEmpty(o)) from[o] = n;
        var seen = new HashSet<GraphNode>(ReferenceEqualityComparer.Instance) { node }; var todo = new Stack<GraphNode>(); todo.Push(node);
        while (todo.Count > 0)
            foreach (var i in todo.Pop().Inputs)
                if (names.Contains(i)) return true;
                else if (!string.IsNullOrEmpty(i) && from.TryGetValue(i, out var p) && seen.Add(p)) todo.Push(p);
        return false;
    }
}
