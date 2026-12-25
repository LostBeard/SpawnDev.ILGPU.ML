using SpawnDev.ILGPU.ML.Graph;

namespace SpawnDev.ILGPU.ML.Onnx;

/// <summary>
/// Compiles an <c>If</c> whose condition is a GRAPH INPUT as ordinary top-level nodes: one compiled graph per condition value, the weights shared.
/// </summary>
/// <remarks>
/// ⚠️ WHY (Plans/merged-decoder-if-splice-2026-12-01.md). Optimum's merged decoders (<c>decoder_model_merged.onnx</c>: Whisper, GPT-2, ...) are ONE
/// <c>If</c> on the graph input <c>use_cache_branch</c>: the else branch is the full decoder, the then branch the with-past decoder, and the weights sit
/// once at top level, shared by both. The alternative export ships the two decoders as separate files with every weight stored twice (MEASURED on
/// whisper-tiny: 113 MB downloaded and resident twice). Running the merged file through <see cref="Operators.IfOperator"/> is correct but MEASURED
/// 21% slower per step on CUDA, reads the condition back from the GPU every run, and its body plan is rebuilt per call as the past grows (31 plan
/// builds in 31 runs, each with permanent constant uploads that are never freed).
/// <para>
/// So the If is replaced at PARSE time by both branches as top-level nodes (each branch's own names under a prefix, so the two copies of
/// <c>/model/decoder/...</c> do not collide) and one <see cref="PinSelectOp"/> per If output. The load path then sees an ordinary graph: weights,
/// Constant nodes, streaming, all unchanged. Before COMPILE, <see cref="Resolve"/> picks one value per condition: the chosen branch's outputs take
/// the If's output names and everything the outputs no longer reach (the other branch) is pruned. The compiler never sees a PinSelect, and each
/// value is a plain top-level compile with the same fusions as the two-file graphs.
/// </para>
/// <para>
/// The caller states the value on the HOST (<see cref="InferenceSession.SetInputValue"/>), so no GPU read is needed. A caller that passes the
/// condition as a tensor still works: the session reads it once per run, which is what the If did.
/// </para>
/// </remarks>
internal static class IfSplice
{
    /// <summary>Internal op standing in for a spliced If's output: inputs [condition, then_output, else_output], output = the If's output.</summary>
    public const string PinSelectOp = "SpawnDevPinSelect";

    /// <summary>
    /// Replace every top-level <c>If</c> whose condition is a graph input (and whose branches hold no nested control flow) by both branches plus
    /// <see cref="PinSelectOp"/> nodes. Returns the condition input names, in first-seen order (empty when nothing was spliced).
    /// </summary>
    public static List<string> SpliceInputConditionedIfs(OnnxGraphProto g)
    {
        var pins = new List<string>();
        var initNames = new HashSet<string>(g.Initializers.Select(t => t.Name), StringComparer.Ordinal);
        var graphInputs = new HashSet<string>(g.Inputs.Select(i => i.Name).Where(n => !initNames.Contains(n)), StringComparer.Ordinal);
        for (int i = 0; i < g.Nodes.Count; i++)
        {
            var node = g.Nodes[i];
            if (node.OpType != "If" || node.Domain is not ("" or "ai.onnx") || node.Inputs.Count < 1 || !graphInputs.Contains(node.Inputs[0])) continue;
            var thenG = node.Attributes.FirstOrDefault(a => a.Name == "then_branch")?.G;
            var elseG = node.Attributes.FirstOrDefault(a => a.Name == "else_branch")?.G;
            if (thenG == null || elseG == null) continue;
            if (HasNestedGraph(thenG) || HasNestedGraph(elseG)) continue;                // a nested body's outer-scope names would need renaming too
            if (thenG.Outputs.Count != node.Outputs.Count || elseG.Outputs.Count != node.Outputs.Count) continue;

            string cond = node.Inputs[0];
            var replacement = new List<OnnxNodeProto>();
            // every name inside gets this in front: a long one would be copied as often
            int pin = pins.IndexOf(cond); string prefix = cond.Length <= 64 ? cond : $"if{(pin < 0 ? pins.Count : pin)}";
            var thenOuts = SpliceBranch(g, thenG, $"{prefix}=1::", replacement);
            var elseOuts = SpliceBranch(g, elseG, $"{prefix}=0::", replacement);
            for (int k = 0; k < node.Outputs.Count; k++)
            {
                if (string.IsNullOrEmpty(node.Outputs[k])) continue;
                replacement.Add(new OnnxNodeProto
                {
                    OpType = PinSelectOp, Domain = "spawndev", Name = $"{(node.Name.Length <= 64 ? node.Name : prefix)}::select{k}",
                    Inputs = new List<string> { cond, thenOuts[k], elseOuts[k] },
                    Outputs = new List<string> { node.Outputs[k] },
                });
            }
            g.Nodes.RemoveAt(i);
            g.Nodes.InsertRange(i, replacement);
            i += replacement.Count - 1;
            if (!pins.Contains(cond)) pins.Add(cond);
        }
        return pins;
    }

    static bool HasNestedGraph(OnnxGraphProto g) => g.Nodes.Any(n => n.Attributes.Any(a => a.G != null || a.Type == OnnxAttributeType.GRAPH));

    // Copies a branch's nodes (and initializers) to the top level under `prefix`; returns the branch's output names as they read after the copy.
    static List<string> SpliceBranch(OnnxGraphProto top, OnnxGraphProto branch, string prefix, List<OnnxNodeProto> into)
    {
        var own = new HashSet<string>(StringComparer.Ordinal);
        foreach (var n in branch.Nodes) foreach (var o in n.Outputs) if (!string.IsNullOrEmpty(o)) own.Add(o);
        foreach (var t in branch.Initializers) own.Add(t.Name);
        string R(string name) => !string.IsNullOrEmpty(name) && own.Contains(name) ? prefix + name : name;   // outer-scope names keep theirs
        foreach (var t in branch.Initializers) top.Initializers.Add(t.CloneWithName(R(t.Name)));
        foreach (var n in branch.Nodes)
        {
            var copy = new OnnxNodeProto
            {
                OpType = n.OpType, Domain = n.Domain, Name = prefix + n.Name,
                Inputs = n.Inputs.Select(R).ToList(), Outputs = n.Outputs.Select(R).ToList(),
                Attributes = n.Attributes,
            };
            // a Constant's tensor carries the OLD name; the loaders key it by the node's output, but keep the two consistent
            if (n.OpType == "Constant" && copy.Outputs.Count > 0)
            {
                var va = n.Attributes.FirstOrDefault(a => a.Name == "value");
                if (va?.T != null)
                    copy.Attributes = n.Attributes.Select(a => a == va ? new OnnxAttributeProto { Name = a.Name, Type = a.Type, T = a.T.CloneWithName(copy.Outputs[0]) } : a).ToList();
            }
            into.Add(copy);
        }
        return branch.Outputs.Select(o => R(o.Name)).ToList();
    }

    /// <summary>True when the graph still holds PinSelect nodes (a spliced If).</summary>
    public static bool HasPins(ModelGraph g) => g.Nodes.Any(n => n.OpType == PinSelectOp);

    /// <summary>
    /// The graph for one set of condition values: each PinSelect's output becomes its chosen branch's output (renamed at the producer, or an
    /// Identity when the chosen value is not produced by a node), the condition inputs are dropped, and nodes the graph outputs no longer reach
    /// are pruned. Returns a NEW graph: the node list, inputs and the mutable dictionaries are copies (a compile with optimization off folds onto
    /// the graph it is given), so <paramref name="union"/> stays reusable.
    /// </summary>
    public static ModelGraph Resolve(ModelGraph union, IReadOnlyDictionary<string, bool> pins)
    {
        var alias = new Dictionary<string, string>(StringComparer.Ordinal);       // chosen branch output -> If output name
        var readAs = new Dictionary<string, string>(StringComparer.Ordinal);      // If output name -> the constant / outer value its consumers read
        var identities = new List<GraphNode>();
        var producedBy = new Dictionary<string, GraphNode>(StringComparer.Ordinal);
        foreach (var n in union.Nodes) foreach (var o in n.Outputs) if (!string.IsNullOrEmpty(o)) producedBy[o] = n;
        var graphOutputs = new HashSet<string>(union.Outputs.Select(o => o.Name), StringComparer.Ordinal);
        var condNames = new HashSet<string>(StringComparer.Ordinal);
        foreach (var n in union.Nodes)
        {
            if (n.OpType != PinSelectOp) continue;
            var cond = n.Inputs[0];
            condNames.Add(cond);
            if (!pins.TryGetValue(cond, out var v))
                throw new InvalidOperationException($"'{cond}' selects a branch of a spliced If: set it with InferenceSession.SetInputValue (or pass it as an input) before running.");
            var chosen = v ? n.Inputs[1] : n.Inputs[2];
            var outName = n.Outputs[0];
            // Rename at the producer when the chosen value is a COMPUTED node output used by nothing else under this name; otherwise copy it.
            // ⚠️ Never a Constant's output (or any initializer): the loaders register a Constant node's output as an initializer and upload its
            // data under that name, so renaming the node alone left the If's output with no data (the gate's ControlFlow_* fixtures, whose
            // branches are one Constant each: zeros, and a 1-element buffer where 11 rows were due).
            if (producedBy.TryGetValue(chosen, out var prod) && prod.OpType != "Constant" && !union.Initializers.ContainsKey(chosen)
                && !graphOutputs.Contains(chosen) && !alias.ContainsKey(chosen)) alias[chosen] = outName;
            // An internal If output that is a constant (or an outer value): its CONSUMERS read the chosen name directly. An Identity of a constant
            // reached the compiler with no inferable shape ("Unknown shape for 'table' (needed by Shape)", ControlFlow_BranchSlice).
            else if (!graphOutputs.Contains(outName)) readAs[outName] = chosen;
            // a graph output keeps its name: copy into it
            else identities.Add(new GraphNode { OpType = "Identity", Inputs = new List<string> { chosen }, Outputs = new List<string> { outName } });
        }
        string A(string s) => s != null && alias.TryGetValue(s, out var a) ? a : s!;
        string I(string s) => s != null && readAs.TryGetValue(s, out var r) ? r : A(s);

        var nodes = new List<GraphNode>();
        foreach (var n in union.Nodes)
        {
            if (n.OpType == PinSelectOp) continue;
            bool touched = n.Inputs.Any(i => alias.ContainsKey(i) || readAs.ContainsKey(i)) || n.Outputs.Any(alias.ContainsKey);
            nodes.Add(!touched ? n : new GraphNode
            {
                OpType = n.OpType, Attributes = n.Attributes, RawAttributes = n.RawAttributes,
                Inputs = n.Inputs.Select(I).ToList(), Outputs = n.Outputs.Select(A).ToList(),
            });
        }
        // ⚠️ A nested body reading an If output by outer-scope name is not rewritten here: Splice only accepts branches with no nested graph,
        // but a body ELSEWHERE in the graph could read one. Refuse rather than leave it reading a name nothing produces.
        foreach (var n in nodes)
            if (n.RawAttributes != null)
                foreach (var body in n.RawAttributes.Values.OfType<OnnxGraphProto>())
                    foreach (var bn in body.Nodes)
                        foreach (var i in bn.Inputs)
                            if (readAs.ContainsKey(i))
                                throw new NotSupportedException($"A control-flow body reads '{i}', the output of a spliced If that resolves to a constant; not supported.");
        nodes.AddRange(identities);

        // keep only what the graph outputs reach (the other branch, and anything only it used, goes)
        var producer = new Dictionary<string, GraphNode>(StringComparer.Ordinal);
        foreach (var n in nodes) foreach (var o in n.Outputs) if (!string.IsNullOrEmpty(o)) producer[o] = n;
        var keep = new HashSet<GraphNode>(ReferenceEqualityComparer.Instance);
        var stack = new Stack<string>(union.Outputs.Select(o => o.Name));
        while (stack.Count > 0)
        {
            var name = stack.Pop();
            if (string.IsNullOrEmpty(name) || !producer.TryGetValue(name, out var p) || !keep.Add(p)) continue;
            foreach (var i in p.Inputs) stack.Push(i);
            if (p.RawAttributes != null)   // a kept node with its own body reads outer names implicitly
                foreach (var body in p.RawAttributes.Values.OfType<OnnxGraphProto>())
                    foreach (var bn in body.Nodes) foreach (var i in bn.Inputs) stack.Push(i);
        }

        // and only the inputs the kept nodes read: a merged decoder's prefill does not take the past at all, so it is not asked for one
        var kept = nodes.Where(keep.Contains).ToList();
        var read = new HashSet<string>(StringComparer.Ordinal);
        foreach (var n in kept)
        {
            foreach (var i in n.Inputs) if (!string.IsNullOrEmpty(i)) read.Add(i);
            if (n.RawAttributes != null)
                foreach (var body in n.RawAttributes.Values.OfType<OnnxGraphProto>())
                    foreach (var bn in body.Nodes) foreach (var i in bn.Inputs) if (!string.IsNullOrEmpty(i)) read.Add(i);
        }
        foreach (var o in union.Outputs) read.Add(o.Name);

        return new ModelGraph
        {
            Name = union.Name,
            Inputs = union.Inputs.Where(i => !condNames.Contains(i.Name) && read.Contains(i.Name)).ToList(),
            Outputs = union.Outputs,
            Nodes = kept,
            Initializers = new Dictionary<string, int[]>(union.Initializers),
            ConstantData = union.ConstantData != null ? new Dictionary<string, int[]>(union.ConstantData) : null,
            FloatConstantData = union.FloatConstantData != null ? new Dictionary<string, float[]>(union.FloatConstantData) : null,
            ScalarTensorNames = union.ScalarTensorNames != null ? new HashSet<string>(union.ScalarTensorNames, StringComparer.Ordinal) : null,
            InitializerDataTypes = union.InitializerDataTypes,
        };
    }

    /// <summary>The condition inputs of the spliced Ifs in <paramref name="union"/>.</summary>
    public static List<string> PinNames(ModelGraph union)
        => union.Nodes.Where(n => n.OpType == PinSelectOp).Select(n => n.Inputs[0]).Distinct(StringComparer.Ordinal).ToList();

    /// <summary>
    /// Compile <paramref name="union"/> at <paramref name="basePins"/> (the session's base executor) and at every other combination of the
    /// conditions, and return the base compile plus a LOAD VIEW: the nodes and initializer names of every variant together. The loaders decide
    /// which weights to upload (and which may stay fp16) from the compiled nodes; from the base compile alone, a weight only the other branch
    /// reads would never be uploaded and that variant would fail at its first run.
    /// </summary>
    public static (CompiledGraph Base, CompiledGraph LoadView, Dictionary<string, CompiledGraph> Variants) CompileVariants(
        ModelGraph union, IReadOnlyList<string> pinNames, IReadOnlyDictionary<string, bool> basePins, Func<ModelGraph, CompiledGraph> compile)
    {
        if (pinNames.Count > 4) throw new NotSupportedException($"{pinNames.Count} input-conditioned Ifs: at most 4 are spliced (2^n compiled variants).");
        var variants = new Dictionary<string, CompiledGraph>(StringComparer.Ordinal);
        CompiledGraph? baseCompiled = null;
        for (int mask = 0; mask < 1 << pinNames.Count; mask++)
        {
            var pins = new Dictionary<string, bool>(StringComparer.Ordinal);
            for (int b = 0; b < pinNames.Count; b++) pins[pinNames[b]] = (mask >> b & 1) == 1;
            var c = compile(Resolve(union, pins));
            variants[Key(pins)] = c;
            if (pinNames.All(p => basePins[p] == pins[p])) baseCompiled = c;
        }
        var all = variants.Values.ToList();
        Dictionary<string, (float[] Values, int[] Shape)>? folded = null;
        foreach (var c in all)
            if (c.OptimizerFoldedInitializers != null)
                foreach (var kv in c.OptimizerFoldedInitializers) (folded ??= new())[kv.Key] = kv.Value;
        var view = new CompiledGraph
        {
            Nodes = all.SelectMany(c => c.Nodes).ToArray(),
            InputNames = baseCompiled!.InputNames, OutputNames = baseCompiled.OutputNames,
            InputShapes = baseCompiled.InputShapes, OutputShapes = baseCompiled.OutputShapes,
            CompiledInputShapes = baseCompiled.CompiledInputShapes,
            InitializerNames = new HashSet<string>(all.SelectMany(c => c.InitializerNames), StringComparer.Ordinal),
            InitializerDataTypes = baseCompiled.InitializerDataTypes, ScalarTensorNames = baseCompiled.ScalarTensorNames,
            FoldedShapeConstants = baseCompiled.FoldedShapeConstants, OptimizerFoldedInitializers = folded,
        };
        return (baseCompiled, view, variants);
    }

    /// <summary>Stable signature of a set of condition values (executor cache key part).</summary>
    public static string Key(IReadOnlyDictionary<string, bool> pins)
        => string.Join("|", pins.OrderBy(kv => kv.Key, StringComparer.Ordinal).Select(kv => $"{kv.Key}={(kv.Value ? 1 : 0)}"));
}
