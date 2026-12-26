using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Onnx;

namespace SpawnDev.ILGPU.ML.TensorFlow;

// Functions, branches, loops, and the lists that loops fill. TensorFlow writes branches and loops in two ways: as a node that names functions (If, While), and as nodes between the others that let a value through or not
// (Switch and Merge, Enter and Exit), which is what version 1 did and what a frozen graph of version 2 becomes unless asked otherwise.
internal sealed partial class TFOperators
{
    /// <summary>Where in the graph a body stands, for the names of what it writes.</summary>
    private string _mark = "";

    private string Function(string attribute) => _node.Attributes.GetValueOrDefault(attribute)?.Function ?? throw Wrong($"does not say which function ({attribute})");
    private TFFunctionDef FunctionOf(string name) => _common.File.Functions.TryGetValue(name, out var function) ? function : throw Wrong($"calls the function '{name}', which the file does not have");

    private string[] Call(string name, string[] arguments, string front)
    {
        var function = FunctionOf(name); if (function.Inputs.Count != arguments.Length) throw Wrong($"calls '{name}' with {arguments.Length} values for {function.Inputs.Count} arguments");
        if (_common.Depth >= 64) throw new InvalidDataException("TensorFlow: the functions of the file call each other without end"); _common.Depth++; Spend(1024 + function.Nodes.Sum(n => 64L + n.Name.Length));
        var scope = new Scope(front, true, function.Nodes); for (int k = 0; k < arguments.Length; k++) scope.Done[function.Inputs[k].Name] = new[] { arguments[k] }; foreach (string value in function.Returns.Values) scope.Read(value);
        var inner = new TFOperators(_common, scope, _graph, _weights) { _mark = _mark }; var results = Returned(function).Select(inner.Result).ToArray(); _common.Depth--; return results;
    }

    private static string[] Returned(TFFunctionDef function) => function.Outputs.Select(o => function.Returns.TryGetValue(o.Name, out var value) ? value : throw new InvalidDataException($"TensorFlow: the function '{function.Name}' does not say what '{o.Name}' is")).ToArray();

    private string Result(string reference)
    {
        var (node, output, _) = _scope.Reference(reference); var (now, inputs, temporaries) = (_node, _in, _temporaries); Visit(node); (_node, _in, _temporaries) = (now, inputs, temporaries); return ValueOf(node, output);
    }

    private void CallFunction() { var results = Call(Function("f"), _in, Named(0) + "/"); for (int k = 0; k < results.Length; k++) Give(k, results[k]); }

    /// <summary>A writer for the graph of a branch or a loop.</summary>
    private TFOperators Inner(string mark, Scope? scope = null) => new(_common, scope ?? _scope, new ModelGraph { Name = Named(0) + "/" + mark }, new(StringComparer.Ordinal)) { _node = _node, _in = _in, _mark = _mark + mark + "/" };

    private int HeldAs(string value) => _common.Lists.TryGetValue(value, out var list) ? OnnxOf(list.Type) : OnnxOf(_common.Values[value].Type) is not 0 and var type ? type : throw No($"a value of the type {TFTensor.TypeName(_common.Values[value].Type)} from a branch or a loop");
    private (string, int, int[]?)[] Results(IEnumerable<string> values) => values.Select(v => (v, HeldAs(v), _common.Values[v].Shape)).ToArray();

    /// <summary>What two shapes for the same value have in common.</summary>
    private static int[]? Both(int[]? a, int[]? b) => a == null || b == null || a.Length != b.Length ? null : a.Zip(b, (p, q) => p == q ? p : -1).ToArray();
    private static bool Alike(int[]? a, int[]? b) => a == null ? b == null : b != null && a.SequenceEqual(b);

    private string Condition(string value)
    {
        var (type, shape) = _common.Values[value]; if (shape is not (null or { Length: 0 }) && !(shape.Length == 1 && shape[0] == 1)) throw No("a condition with more than one value"); int onnx = OnnxOf(type); if (onnx == 0) throw No($"a condition of the type {TFTensor.TypeName(type)}");
        if (onnx != OnnxDataType.BOOL) value = Do("Not", new[] { Do("Equal", new[] { value, Number(0, onnx) }) }); return shape is { Length: 0 } ? value : Reshape(value, L());
    }

    // ── Branches ──

    private void If()
    {
        var given = _in[1..]; string yes = Function("then_branch"), no = Function("else_branch"); if (Fixed(0) is { Length: 1 } known) { var y = Call(known[0] != 0 ? yes : no, given, Named(0) + "/"); for (int k = 0; k < y.Length; k++) Give(k, y[k]); return; }
        Branches(Condition(_in[0]), (b, front) => b.Call(yes, given, front), (b, front) => b.Call(no, given, front));
    }

    private void Branches(string condition, Func<TFOperators, string, string[]> yes, Func<TFOperators, string, string[]> no)
    {
        TFOperators a = Inner("then"), b = Inner("else"); string[] first = yes(a, Named(0) + "/then/"), second = no(b, Named(0) + "/else/"); if (first.Length != second.Length) throw Wrong("has branches with different numbers of results");
        var bodies = (Body(Named(0) + "/then", a, Array.Empty<(string, int, int[]?)>(), a.Results(first)), Body(Named(0) + "/else", b, Array.Empty<(string, int, int[]?)>(), b.Results(second)));
        var outputs = first.Select((v, k) =>
        {
            if (HeldAs(v) != HeldAs(second[k])) throw Wrong("has branches with results of different types"); if (_common.Lists.TryGetValue(v, out var list)) return Listed(Named(k), list, k); return Out(Both(_common.Values[v].Shape, _common.Values[second[k]].Shape), _common.Values[v].Type, k);
        }).ToArray();
        Add("If", new[] { condition }, outputs); With(("then_branch", bodies.Item1), ("else_branch", bodies.Item2));
    }

    /// <summary>The end of a branch in TensorFlow 1's way. Its two inputs come from Switch nodes with the same condition, one from each side; between here and there, each pair of a Merge and its Switch nodes is a branch inside the branch.</summary>
    private void Merge()
    {
        if (_node.Inputs.Count(i => !i.StartsWith('^')) != 2) throw No("other than two inputs"); if (Wanted(1)) throw No("the number of the branch taken"); var ends = _node.Inputs.Take(2).Select(Switches).ToArray(); var all = ends.SelectMany(e => e).ToArray(); if (all.Length == 0) throw No("two values without a condition");
        string Asked(TFNodeDef s) { string at = s.Inputs[1]; while (_scope.Reference(at) is var (n, _, _) && _scope.Nodes.TryGetValue(n, out var node) && node.Op == "Identity") at = node.Inputs[0]; return at; }
        string asked = Asked(all[0].Switch); var sides = ends.Select(e => e.Select(s => s.Side).Distinct().ToArray()).ToArray(); if (all.Any(s => Asked(s.Switch) != asked) || sides.Any(s => s.Length > 1)) throw No("branches that depend on several conditions at once");
        int first = sides[0].Length == 1 ? sides[0][0] : 1 - sides[1][0]; if (sides[1].Length == 1 && sides[1][0] == first) throw Wrong("gets both values from the same side of a condition"); string yes = _node.Inputs[first == 1 ? 0 : 1], no = _node.Inputs[first == 1 ? 1 : 0];
        string condition = Result(asked); Scope Within(int side, string front)
        {
            var scope = new Scope(front, _scope); foreach (var (s, of) in all) if (of == side && !scope.Done.ContainsKey(s.Name)) scope.Done[s.Name] = side == 0 ? new[] { Result(s.Inputs[0]) } : new[] { null, Result(s.Inputs[0]) }; return scope;
        }
        string[] Of(TFOperators writer, int side, string front, string value) => new[] { new TFOperators(_common, Within(side, front), writer._graph, writer._weights) { _mark = writer._mark }.Result(value) };
        if (_common.Constants.GetValueOrDefault(condition) is { Length: 1 } known) { Give(0, Of(this, known[0] != 0 ? 1 : 0, Named(0) + "/", known[0] != 0 ? yes : no)[0]); return; }
        Branches(Condition(condition), (b, front) => Of(b, 1, front, yes), (b, front) => Of(b, 0, front, no));
    }

    /// <summary>The Switch nodes that let this value through, and from which side it comes. A constant hangs on one only by the order it is computed in.</summary>
    private List<(TFNodeDef Switch, int Side)> Switches(string from)
    {
        var found = new List<(TFNodeDef, int)>(); var seen = new HashSet<(string, int, int)>(); var stack = new Stack<(string Value, int Inside)>(); stack.Push((from, 0));
        while (stack.TryPop(out var at))
        {
            var (name, output, _) = _scope.Reference(at.Value); if (!seen.Add((name, output, at.Inside))) continue; Spend(64); if (!_scope.Nodes.TryGetValue(name, out var node) || node.Inputs.Count == 0) continue; int inside = at.Inside;
            if (node.Op is "Switch" or "RefSwitch") { if (inside == 0) { found.Add((node, output)); continue; } inside--; }
            else if (node.Op is "Merge" or "RefMerge") inside++;
            else if (node.Op is "Exit" or "RefExit") { foreach (var enter in FrameOf(node).Enters) stack.Push((enter.Inputs[0], inside)); continue; }
            foreach (string input in node.Inputs) stack.Push((input, inside));
        }
        return found;
    }

    // ── Loops ──

    private void While()
    {
        string test = Function("cond"), step = Function("body"); var function = FunctionOf(step); if (function.Inputs.Count != _in.Length || function.Outputs.Count != _in.Length) throw Wrong($"has {_in.Length} values, and '{step}' takes {function.Inputs.Count} and gives {function.Outputs.Count}");
        Loop(_in, new Scope("", true, function.Nodes), name => function.Inputs.FindIndex(i => i.Name == name), Returned(function), (writer, values, front) => writer.Call(test, values, front)[0], (writer, values, front) => writer.Call(step, values, front), Give);
    }

    private sealed record Frame(List<TFNodeDef> Enters, List<TFNodeDef> Merges, List<TFNodeDef> Switches, List<TFNodeDef> Exits, TFNodeDef Test);

    /// <summary>The loop an Exit belongs to.</summary>
    private Frame FrameOf(TFNodeDef exit)
    {
        TFNodeDef At(string reference, params string[] ops) => _scope.Nodes.TryGetValue(_scope.Reference(reference).Node, out var n) && ops.Contains(n.Op) && n.Inputs.Count > 0 ? n : throw new InvalidDataException($"TensorFlow: the loop of '{exit.Name}' has no {ops[0]}");
        var enter = At(At(At(exit.Inputs[0], "Switch", "RefSwitch").Inputs[0], "Merge", "RefMerge").Inputs[0], "Enter", "RefEnter"); string name = enter.GetAttrString("frame_name"); if (_common.Frames.TryGetValue((_scope.Nodes, name), out var known)) return known; Spend(16L * _scope.Nodes.Count);
        var enters = _scope.Nodes.Values.Where(n => n.Op is "Enter" or "RefEnter" && n.Inputs.Count > 0 && n.GetAttrString("frame_name") == name).ToList(); var of = enters.Select(n => n.Name).ToHashSet(StringComparer.Ordinal);
        var merges = _scope.Nodes.Values.Where(n => n.Op is "Merge" or "RefMerge" && n.Inputs.Count >= 2 && of.Contains(_scope.Reference(n.Inputs[0]).Node)).ToList(); var places = merges.Select((m, i) => (m.Name, i)).ToDictionary(p => p.Name, p => p.i, StringComparer.Ordinal);
        var switches = _scope.Nodes.Values.Where(n => n.Op is "Switch" or "RefSwitch" && n.Inputs.Count >= 2 && places.ContainsKey(_scope.Reference(n.Inputs[0]).Node) && _scope.Nodes.TryGetValue(_scope.Reference(n.Inputs[1]).Node, out var asked) && asked.Op == "LoopCond").ToList(); var let = switches.Select(n => n.Name).ToHashSet(StringComparer.Ordinal);
        if (switches.Count == 0) throw new InvalidDataException($"TensorFlow: the loop of '{exit.Name}' has no condition"); var exits = _scope.Nodes.Values.Where(n => n.Op is "Exit" or "RefExit" && n.Inputs.Count > 0 && let.Contains(_scope.Reference(n.Inputs[0]).Node)).ToList();
        return _common.Frames[(_scope.Nodes, name)] = new(enters, merges, switches, exits, At(switches[0].Inputs[1], "LoopCond"));
    }

    /// <summary>A loop in TensorFlow 1's way: Merge takes a value from Enter the first time and from NextIteration then; Switch passes it to the body, or to Exit when the condition says so.</summary>
    private void Exit()
    {
        var frame = FrameOf(_node); int n = frame.Merges.Count; var place = frame.Merges.Select((m, i) => (m.Name, i)).ToDictionary(p => p.Name, p => p.i, StringComparer.Ordinal); int Of(TFNodeDef node) => place[_scope.Reference(node.Inputs[0]).Node]; TFNodeDef At(string reference) => _scope.Nodes[_scope.Reference(reference).Node];
        var enters = frame.Enters.ToDictionary(e => e.Name, e => Result(e.Inputs[0]), StringComparer.Ordinal); var given = frame.Merges.Select(m => enters[_scope.Reference(m.Inputs[0]).Node]).ToArray();
        foreach (var m in frame.Merges) if (!_scope.Nodes.TryGetValue(_scope.Reference(m.Inputs[1]).Node, out var back) || back.Op is not ("NextIteration" or "RefNextIteration") || back.Inputs.Count == 0) throw Wrong("ends a loop that does not go back to its start"); var next = frame.Merges.Select(m => At(m.Inputs[1]).Inputs[0]).ToArray();
        var argument = frame.Merges.Select((m, i) => (m.Name, i)).Concat(frame.Switches.Select(s => (s.Name, Of(s)))).ToDictionary(p => p.Item1, p => p.Item2, StringComparer.Ordinal);
        Scope Within(string front, string[] values)
        {
            var scope = new Scope(front, _scope); foreach (var (name, value) in enters) scope.Done[name] = new[] { value }; foreach (var m in frame.Merges) scope.Done[m.Name] = new[] { values[place[m.Name]] }; foreach (var s in frame.Switches) scope.Done[s.Name] = new[] { null, values[Of(s)] }; return scope;
        }
        TFOperators With(TFOperators writer, string[] values, string front) => new(_common, Within(front, values), writer._graph, writer._weights) { _mark = writer._mark };
        Loop(given, _scope, name => argument.GetValueOrDefault(name, -1), next, (writer, values, front) => With(writer, values, front).Result(frame.Test.Inputs[0]), (writer, values, front) => { var inside = With(writer, values, front); return next.Select(inside.Result).ToArray(); },
            (k, value) => { foreach (var exit in frame.Exits) if (argument[_scope.Reference(exit.Inputs[0]).Node] == k) _scope.Done[exit.Name] = new[] { value }; });
        if (_scope.Done[_node.Name].Length == 0) throw Wrong("ends a loop without a value");
    }

    /// <summary>
    /// A loop becomes one of ONNX: the condition is asked before every step, the first one too, so once here and then at the end of the body for the step after it. A value that no step changes is read from outside, which keeps constants constant.
    /// A list that every step gives its next element is what the loop collects, and costs no copy of the list a step.
    /// </summary>
    /// <param name="about">Where the names in <paramref name="next"/> are.</param>
    /// <param name="argument">Which of the values a name in the body stands for, -1 for none.</param>
    private void Loop(string[] given, Scope about, Func<string, int> argument, string[] next, Func<TFOperators, string[], string, string> test, Func<TFOperators, string[], string, string[]> step, Action<int, string> give)
    {
        int n = given.Length; var changing = new List<int>(); var collected = new List<int>();
        for (int k = 0; k < n; k++) if (Followed(next[k]).Value == k) give(k, given[k]); else (Collects(k) ? collected : changing).Add(k);
        if (changing.Count == 0) { if (collected.Count > 0) throw Wrong("has a loop without an end"); return; }
        var state = (string[])given.Clone(); foreach (int k in changing) if (_common.Lists.ContainsKey(given[k])) state[k] = Whole(given[k], true);
        string first = Condition(test(this, state, Named(0) + "/first/")); var shapes = state.Select(v => _common.Values[v].Shape).ToArray();
        for (int pass = 0; ; pass++)
        {
            string mark = pass == 0 ? "body" : "body" + pass, name = Named(0) + "/" + mark; var inner = Inner(mark); var values = (string[])state.Clone();
            foreach (int k in changing) { values[k] = $"{name}/state{k}"; inner.Stands(values[k], state[k], shapes[k]); }
            foreach (int k in collected) { values[k] = $"{name}/list{k}"; _common.Values[values[k]] = (Variant, null); _common.Lists[values[k]] = _common.Lists[given[k]] with { Collects = true, Empty = false }; }
            var after = step(inner, values, name + "/"); bool settled = true;
            foreach (int k in changing) if (Both(shapes[k], _common.Values[after[k]].Shape) is var both && !Alike(both, shapes[k])) { shapes[k] = both; settled = false; }
            if (!settled) continue;       // a side that a step changes is known in none; the body is written again with what is left, under other names
            foreach (int k in changing) if (HeldAs(after[k]) != HeldAs(state[k])) throw Wrong("has a step that changes the type of a value"); var asked = (string[])after.Clone(); foreach (int k in collected) asked[k] = values[k];
            string again = inner.Condition(test(inner, asked, name + "/again/")); var inputs = changing.Select(k => (values[k], HeldAs(values[k]), shapes[k])).Prepend(($"{name}/go", OnnxDataType.BOOL, Array.Empty<int>())).Prepend(($"{name}/step", OnnxDataType.INT64, Array.Empty<int>())).ToArray();
            var body = Body(name, inner, inputs!, inner.Results(changing.Select(k => after[k])).Prepend((again, OnnxDataType.BOOL, Array.Empty<int>())).Concat(inner.Results(collected.Select(k => after[k]))).ToArray()); var outputs = new List<string>();
            foreach (int k in changing) { string y = $"{Named(0)}/end{k}"; Stands(y, values[k], shapes[k]); outputs.Add(y); give(k, y); } var rows = collected.Select(k => $"{Named(0)}/rows{k}").ToArray();
            Add("Loop", changing.Select(k => state[k]).Prepend(first).Prepend("").ToArray(), outputs.Concat(rows).ToArray()); With(("body", body));
            for (int i = 0; i < rows.Length; i++)
            {
                // elements that no step reached are 0
                int k = collected[i]; var list = _common.Lists[given[k]]; var (type, one) = _common.Values[after[k]]; string all = rows[i]; if (one == null) throw No("a list with elements of which the file does not say how many dimensions they have"); object missing = Less(list.Count, Side(all, null, 0));
                string y = Do("Pad", new[] { all, Sizes(Enumerable.Repeat((object)0L, one.Length + 1).Append(missing).Concat(Enumerable.Repeat((object)0L, one.Length)).ToArray()) }); _common.Lists[y] = new(type, one, list.Count); _common.Values[y] = (Variant, one.Prepend(Known(list.Count)).ToArray()); give(k, y);
            }
            return;
        }

        (int Value, TFNodeDef? Node) Followed(string reference)
        {
            for (int i = 0; i < 1000; i++)
            {
                string at = about.Reference(reference).Node; if (argument(at) is >= 0 and var k) return (k, null); if (!about.Nodes.TryGetValue(at, out var node)) return (-1, null); if (node.Op is not ("Identity" or "Enter" or "StopGradient") || node.Inputs.Count == 0) return (-1, node); reference = node.Inputs[0];
            }
            throw Wrong("has a loop in which values stand for each other");
        }

        // every step writes one element, in the order of the steps, and reads none
        bool Collects(int k)
        {
            if (!_common.Lists.TryGetValue(given[k], out var list) || !list.Empty || Followed(next[k]).Node is not { } write) return false; int from; if (write.Op == "TensorListSetItem") from = 0; else if (write.Op == "TensorArrayWriteV3") from = 3; else return false; if (write.Inputs.Count <= from || Followed(write.Inputs[from]).Value != k) return false;
            int counter = Followed(write.Inputs[1]).Value; if (counter < 0 || _common.Constants.GetValueOrDefault(given[counter]) is not [0f] || Followed(next[counter]).Node is not { } plus || plus.Op is not ("Add" or "AddV2") || plus.Inputs.Count < 2) return false;
            bool One(string value) => Followed(value).Node is { Op: "Const" } c && c.Attributes.TryGetValue("value", out var v) && v.Tensor is { Count: 1 } t && OnnxOf(t.DataType) != 0 && t.Decode(ref _common.Spread)[0] == 1 || Followed(value).Value is >= 0 and var same && Followed(next[same]).Value == same && _common.Constants.GetValueOrDefault(given[same]) is [1f];
            if (!(Followed(plus.Inputs[0]).Value == counter && One(plus.Inputs[1]) || Followed(plus.Inputs[1]).Value == counter && One(plus.Inputs[0]))) return false;
            return about.Nodes.Values.All(node => node == write || node.Op is "Identity" or "Enter" or "Switch" or "Merge" or "Exit" or "NextIteration" or "LoopCond" || !node.Inputs.Any(i => !i.StartsWith('^') && Followed(i).Value == k));
        }
    }

    /// <summary>A name for a value in a body or behind a loop: like another one, but for the shape.</summary>
    private void Stands(string name, string like, int[]? shape)
    {
        Note(name, _common.Values[like].Type, shape); if (!_common.Lists.TryGetValue(like, out var list)) return;
        _common.Lists[name] = new(list.Type, shape?[1..], shape != null && shape[0] >= 0 ? (long)shape[0] : Side(name, null, 0)); _graph.InitializerDataTypes![name] = OnnxOf(list.Type);
    }

    // ── Lists: all elements in one value, one behind the other ──

    private const int Variant = 21;

    /// <param name="Empty">Only its length is known yet: nothing stands behind it in the graph.</param>
    /// <param name="Collects">In the body of a loop: a list that the loop collects.</param>
    private sealed record Kept(int Type, int[]? Element, object Count, bool Empty = false, bool Collects = false);

    private string Listed(string name, Kept list, int output = 0)
    {
        _common.Values[name] = (Variant, list.Element?.Prepend(Known(list.Count)).ToArray()); _common.Lists[name] = list; if (OnnxOf(list.Type) == 0) throw No($"a list of values of the type {TFTensor.TypeName(list.Type)}"); if (!list.Empty) _graph.InitializerDataTypes![name] = OnnxOf(list.Type); Give(output, name); return name;
    }

    private Kept List(int k) => _common.Lists.TryGetValue(Value(k), out var list) ? list.Collects ? throw No("a list that a loop fills and reads") : list : throw No("a list that comes from elsewhere");

    /// <summary>The elements of a list, zeros where none was set.</summary>
    private string Whole(string value, bool replaced = false)
    {
        var list = _common.Lists[value]; if (!list.Empty) return value; var one = list.Element; if (one == null || one.Any(d => d < 0) && !(replaced && list.Count is 1L)) throw No("a list of which the file does not say how large its elements are");
        one = Array.ConvertAll(one, d => Math.Max(d, 1)); string y = Do("Expand", new[] { Number(0, OnnxOf(list.Type)), Sizes(one.Select(d => (object)(long)d).Prepend(list.Count).ToArray()) }); _common.Lists[y] = list with { Empty = false, Element = one }; _common.Values[y] = (Variant, one.Prepend(Known(list.Count)).ToArray()); return y;
    }

    /// <summary>One name for all values that are the same side of the same picture: a graph asks for a length wherever it needs one.</summary>
    private string Alike(string value) => _common.Taken.TryGetValue(value, out var side) ? $"{side.Of}[{side.Side}]" : value;

    /// <summary>The length of a list: a single whole number, as a list of one.</summary>
    private object Length(int k) => Fixed(k) is { Length: 1 } v ? (long)v[0] : _common.Counted.TryGetValue(Alike(Value(k)), out var known) ? known : _common.Counted[Alike(Value(k))] = Reshape(Cast(In(k), OnnxDataType.INT64), L(1));

    private int[]? Element(int k) => Partly(k) is { } v ? v is [-1f] && Sides(k) is { Length: 0 } ? null : Resolved(v, null) : null;

    /// <summary>TensorFlow 1's TensorArray is the same with another way to write it: what goes from node to node there, the flow, is the list here.</summary>
    private void Lists()
    {
        string op = _node.Op; bool array = op.StartsWith("TensorArray"); int list = !array ? 0 : _in.Length - 1; int type = _node.GetAttrType(array ? "dtype" : "element_dtype", Float);
        switch (op)
        {
            case "TensorArrayV3": _common.Values[Named(0)] = (20, Array.Empty<int>()); Give(0, Named(0)); Listed(Named(1), new(type, _node.GetAttrShape("element_shape"), Length(0), true), 1); break;
            case "TensorListReserve": Listed(Named(0), new(type, Element(0), Length(1), true)); break;
            case "EmptyTensorList": Listed(Named(0), new(type, Element(0), 0L, true)); break;
            case "TensorListFromTensor": { var x = Sides(0) ?? throw No("elements of which the file does not say how many dimensions they have"); Do("Identity", new[] { In(0) }, Listed(Named(0), new(Kind(0), x[1..], Side(0, 0)))); break; }
            case "TensorListSetItem" or "TensorArrayWriteV3":
                {
                    int item = 2; if (_common.Lists.TryGetValue(Value(list), out var into) && into.Collects) { Same(item); break; }
                    into = List(list); var one = Sides(item); if (into.Count is 1L && one != null) { Do("Unsqueeze", new[] { In(item), Ints(0) }, Listed(Named(0), into with { Element = one, Empty = false })); break; }       // the only one: there is nothing else to keep
                    if (into.Empty && one != null) _common.Lists[Value(list)] = into with { Element = one }; string all = Whole(Value(list)); Do("ScatterND", new[] { all, Reshape(Cast(In(1), OnnxDataType.INT64), L(1, 1)), Do("Unsqueeze", new[] { In(item), Ints(0) }) }, Listed(Named(0), _common.Lists[all])); break;
                }
            case "TensorListGetItem" or "TensorArrayReadV3":
                {
                    var held = List(list); string y = Do("Gather", new[] { Whole(Value(list)), Reshape(Cast(In(1), OnnxDataType.INT64), L(1, 1)) }, null, ("axis", 0L)); Do("Squeeze", new[] { y, Ints(0, 1) }, Out(held.Element, held.Type)); break;
                }
            case "TensorListStack": { var held = List(0); Do("Identity", new[] { Whole(Value(0)) }, Out(held.Element?.Prepend(Known(held.Count)).ToArray(), held.Type)); break; }
            case "TensorListGather" or "TensorArrayGatherV3":
                {
                    var held = List(list); if (Ordered(1, held.Count)) { Do("Identity", new[] { Whole(Value(list)) }, Out(held.Element?.Prepend(Known(held.Count)).ToArray(), held.Type)); break; } string at = Do("Unsqueeze", new[] { Cast(In(1), OnnxDataType.INT64), Ints(1) }); Do("GatherND", new[] { Whole(Value(list)), at }, Out(held.Element?.Prepend(Sides(1)?[0] ?? -1).ToArray(), held.Type)); break;
                }
            case "TensorListScatterIntoExistingList" or "TensorArrayScatterV3":
                {
                    int values = array ? 2 : 1, places = array ? 1 : 2; var into = List(list); if (into.Empty && Sides(values) is { Length: > 0 } x) _common.Lists[Value(list)] = into = into with { Element = x[1..] };
                    // all of them, in order: the values as they are
                    if (into.Empty && Ordered(places, into.Count)) { Do("Identity", new[] { In(values) }, Listed(Named(0), into with { Empty = false })); break; }
                    string all = Whole(Value(list)); Do("ScatterND", new[] { all, Do("Unsqueeze", new[] { Cast(In(places), OnnxDataType.INT64), Ints(1) }), In(values) }, Listed(Named(0), _common.Lists[all])); break;
                }
            case "TensorListLength" or "TensorArraySizeV3": { var of = _common.Lists.GetValueOrDefault(Value(list)) ?? throw No("a list that comes from elsewhere"); if (of.Count is long n) OutConstant(new[] { (float)n }, Array.Empty<int>(), Int32); else Reshape(Cast(Text(of.Count), OnnxDataType.INT32), L(), Out(Array.Empty<int>(), Int32)); _common.Counted[Named(0)] = of.Count; break; }
            case "TensorListPushBack": { var into = List(0); string one = Do("Unsqueeze", new[] { In(1), Ints(0) }); var made = into with { Element = Sides(1), Count = Plus(into.Count, 1), Empty = false }; if (into.Empty && into.Count is 0L) Do("Identity", new[] { one }, Listed(Named(0), made)); else Do("Concat", new[] { Whole(Value(0)), one }, Listed(Named(0), made), ("axis", 0L)); break; }
            case "TensorListPopBack": { var held = List(0); string all = Whole(Value(0)); Slice(all, L(0), L(-1), L(0), null, Listed(Named(0), held with { Count = Plus(held.Count, -1), Empty = false })); Do("Squeeze", new[] { Slice(all, L(-1), L(End), L(0)), Ints(0) }, Out(held.Element, held.Type, 1)); break; }
            case "TensorListResize":
                {
                    var held = List(0); object size = Length(1); if (held.Empty) { Listed(Named(0), held with { Count = size }); break; } int rank = held.Element?.Length ?? throw No("elements of which the file does not say how many dimensions they have"); var zeros = Enumerable.Repeat((object)0L, rank);
                    string longer = Do("Pad", new[] { Whole(Value(0)), Sizes(zeros.Prepend(0L).Append(size).Concat(zeros).ToArray()) }); Do("Slice", new[] { longer, Ints(0), Text(size), Ints(0) }, Listed(Named(0), held with { Count = size })); break;
                }
            case "TensorListConcatV2" or "TensorListConcat" or "TensorArrayConcatV3":
                {
                    var held = List(list); var one = held.Element; if (one is not { Length: > 0 }) throw No("elements of which the file does not say how many dimensions they have"); if (Wanted(1)) throw No("the lengths of the elements"); string all = Whole(Value(list)); var full = one.Prepend(Known(held.Count)).ToArray();
                    Shaped(all, Enumerable.Range(2, one.Length - 1).Select(d => Side(all, full, d)).Prepend(Product(held.Count, Side(all, full, 1))).ToArray(), Out(one.Skip(1).Prepend(full[0] >= 0 && one[0] >= 0 ? checked(full[0] * one[0]) : -1).ToArray(), held.Type)); break;
                }
            default: throw NotTranslated();
        }
    }

    /// <summary>Whether a value is 0, 1, 2, ... up to the length of the list, by the way it is made.</summary>
    private bool Ordered(int k, object count)
    {
        if (count is long all && Fixed(k) is { } known) return known.Length == all && known.Select((v, i) => v == i).All(v => v); string at = _node.Inputs[k]; TFNodeDef? node = null; for (int i = 0; i < 16 && _scope.Nodes.TryGetValue(_scope.Reference(at).Node, out node) && node.Op == "Identity"; i++) at = node.Inputs[0]; if (node is not { Op: "Range", Inputs.Count: >= 3 }) return false;
        string Of(int i) { var (n, o, _) = _scope.Reference(node.Inputs[i]); return ValueOf(n, o); } if (_common.Constants.GetValueOrDefault(Of(0)) is not [0f] || _common.Constants.GetValueOrDefault(Of(2)) is not [1f]) return false; string end = Of(1);
        return count is long n ? _common.Constants.GetValueOrDefault(end) is [var v] && v == n : _common.Counted.TryGetValue(Alike(end), out var same) && ReferenceEquals(same, count);
    }
}
