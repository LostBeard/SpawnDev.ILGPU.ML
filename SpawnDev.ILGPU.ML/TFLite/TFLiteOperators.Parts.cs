using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Onnx;

namespace SpawnDev.ILGPU.ML.TFLite;

// Parts of a file that stand for one operator (branches, loops, functions), the values a model keeps from run to run, and operators TensorFlow Lite knows only by their names.
internal sealed partial class TFLiteOperators
{
    /// <summary>What all parts of a model have in common.</summary>
    private sealed class Common(ModelGraph graph)
    {
        public readonly ModelGraph Graph = graph; public readonly Dictionary<string, Kept> Variables = new(StringComparer.Ordinal); public long Spent, Unpacked; public int Depth, Bodies;
    }

    /// <summary>A variable: the name it is read under, and that of its newest value.</summary>
    private sealed class Kept(string name, int[] shape, float[]? initial) { public readonly string Name = name; public readonly int[] Shape = shape; public readonly float[]? Initial = initial; public string Now = name; }

    /// <summary>No file nests its parts deeper; one that contains itself has no end.</summary>
    private const int MostNested = 12;

    // ── Tensors ──

    /// <summary>A name for every tensor of a part. The nodes know values by name, the file by number: names may be missing or stand twice in it.</summary>
    internal static string[] NamesOf(TFLiteSubGraph part, string front = "")
    {
        var names = new string[part.Tensors.Length]; var taken = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < names.Length; i++)
        {
            string name = front + (string.IsNullOrEmpty(part.Tensors[i].Name) ? $"tensor_{i}" : part.Tensors[i].Name);
            names[i] = taken.Add(name) ? name : $"{name}#{i}"; if (names[i] != name) taken.Add(names[i]);
        }
        return names;
    }

    internal static bool IsConstant(TFLiteModel model, TFLiteTensor t) => t.BufferIndex >= 0 && t.BufferIndex < model.Buffers.Length && model.Buffers[t.BufferIndex].DataLength > 0;

    /// <summary>Weights, biases, shapes. Those with more than <paramref name="resident"/> values are left in the file where <paramref name="deferred"/> takes them.</summary>
    internal void Constants(Dictionary<string, TFLiteTensor>? deferred, int resident)
    {
        for (int i = 0; i < _part.Tensors.Length; i++)
        {
            var tensor = _part.Tensors[i]; if (!IsConstant(_model, tensor)) continue;
            string name = _names[i]; int elements = _model.ConstantElements(tensor);
            // any number of tensors may name one buffer, and each of them is unpacked for itself
            if ((_common.Unpacked += elements * 4L) > 16L * _file.Length + (64 << 20)) throw new InvalidDataException("TFLite: the tensors are the same bytes over and over");
            _graph.Initializers[name] = tensor.Shape;
            if (deferred != null && elements > resident && tensor.SparsityOffset == 0 && TFLiteModel.BytesOf(tensor.Type, 1) > 0) deferred[name] = tensor; else if (_model.GetTensorData(tensor) is { } data) _weights[name] = data;
        }
    }

    // ── Parts of the file ──

    private TFLiteSubGraph Part(int index) => index > 0 && index < _model.Subgraphs.Length ? _model.Subgraphs[index] : throw new InvalidDataException($"TFLite: {_model.GetOperatorName(_op.OpcodeIndex)} names part {index} of {_model.Subgraphs.Length}");

    /// <summary>Writes the operators of another part of the file into this graph, with the given values as its inputs. The result: the names of its outputs.</summary>
    private string[] Inline(int index, string[] inputs)
    {
        var part = Part(index); if (part.Inputs.Length != inputs.Length) throw new InvalidDataException($"TFLite: {inputs.Length} values for the {part.Inputs.Length} inputs of part {index}");
        if (++_common.Depth > MostNested) throw new InvalidDataException("TFLite: the parts of the file contain each other");
        var names = NamesOf(part, Temporary() + "::"); Spend(names.Sum(n => 2L * n.Length)); var inner = new TFLiteOperators(_model, part, _graph, _weights, names, _common);
        inner.Constants(null, 0);
        for (int k = 0; k < inputs.Length; k++) inner._values[inner.Tensor(part.Inputs, k)] = inputs[k];
        foreach (var op in part.Operators) inner.Convert(op);
        _common.Depth--;
        return Enumerable.Range(0, part.Outputs.Length).Select(k => inner._values[inner.Tensor(part.Outputs, k)]).ToArray();
    }

    /// <summary>A graph of its own for a branch or a loop. It reads the values around it by name.</summary>
    private OnnxGraphProto Body(string name, (string Name, int Type, int[] Shape)[] inputs, Func<TFLiteOperators, (string Value, int Type, int[] Shape)[]> write)
    {
        var graph = new ModelGraph { Name = name }; var weights = new Dictionary<string, float[]>(); _common.Bodies++;
        var inner = new TFLiteOperators(_model, _part, graph, weights, _names, _common) { _op = _op, _code = _code, _options = _options, _front = name + "/" };
        var body = new OnnxGraphProto { Name = name }; var results = write(inner); int count = 0;
        static OnnxValueInfoProto Value(string name, int type, int[]? shape) => new() { Name = name, ElemType = type, HasShape = shape != null, Shape = shape?.Select(d => new OnnxDimension { DimValue = d >= 0 ? d : null }).ToList() ?? new() };
        foreach (var (value, type, shape) in inputs) body.Inputs.Add(Value(value, type, shape));
        foreach (var (value, type, shape) in results) { string output = $"{name}/result{count++}"; inner.Add("Identity", new[] { value }, new[] { output }); body.Outputs.Add(Value(output, type, shape)); }
        var used = new HashSet<string>(graph.Nodes.SelectMany(n => n.Inputs.Concat(n.Outputs)), StringComparer.Ordinal);
        foreach (var (value, type) in graph.InitializerDataTypes!) if (used.Contains(value) && !graph.Initializers.ContainsKey(value) && inputs.All(i => i.Name != value)) body.ValueInfo.Add(Value(value, type, null));
        foreach (var (value, shape) in graph.Initializers)
            if (weights.TryGetValue(value, out var data)) body.Initializers.Add(new OnnxTensorProto { Name = value, DataType = graph.InitializerDataTypes[value], Dims = graph.ScalarTensorNames!.Contains(value) ? Array.Empty<long>() : L(shape), FloatData = data });
        foreach (var node in graph.Nodes)
        {
            var proto = new OnnxNodeProto { OpType = node.OpType, Inputs = node.Inputs, Outputs = node.Outputs };
            foreach (var (key, value) in node.GetTypedAttributes())
                proto.Attributes.Add(value switch
                {
                    long v => new() { Name = key, Type = OnnxAttributeType.INT, I = v },
                    double v => new() { Name = key, Type = OnnxAttributeType.FLOAT, F = (float)v },
                    string v => new() { Name = key, Type = OnnxAttributeType.STRING, S = System.Text.Encoding.UTF8.GetBytes(v) },
                    long[] v => new() { Name = key, Type = OnnxAttributeType.INTS, Ints = v },
                    float[] v => new() { Name = key, Type = OnnxAttributeType.FLOATS, Floats = v },
                    string[] v => new() { Name = key, Type = OnnxAttributeType.STRINGS, Strings = v.Select(System.Text.Encoding.UTF8.GetBytes).ToList() },
                    OnnxGraphProto v => new OnnxAttributeProto { Name = key, Type = OnnxAttributeType.GRAPH, G = v },
                    _ => throw new InvalidOperationException($"{node.OpType}: {key} is a {value.GetType().Name}"),
                });
            body.Nodes.Add(proto);
        }
        return body;
    }

    private void With(params (string Name, OnnxGraphProto Body)[] bodies) => _graph.Nodes[^1].RawAttributes = bodies.ToDictionary(b => b.Name, b => (object)b.Body);
    private string[] Rest(int from) => Enumerable.Range(from, Math.Max(0, _op.Inputs.Length - from)).Select(In).ToArray();
    private string[] Outs() => Enumerable.Range(0, _op.Outputs.Length).Select(Out).ToArray();

    private void Call(int part) { var y = Inline(part, All()); if (y.Length != _op.Outputs.Length) throw new InvalidDataException($"TFLite: part {part} has {y.Length} outputs"); for (int k = 0; k < y.Length; k++) Do("Identity", new[] { y[k] }, Out(k)); }

    private (string, int, int[])[] Results(string[] values) => values.Length == _op.Outputs.Length ? values.Select((v, k) => (v, OutType(k), OutDims(k))).ToArray() : throw new InvalidDataException($"TFLite: a part with {values.Length} outputs for {_op.Outputs.Length}");

    private void If()
    {
        var given = Rest(1); string name = Temporary(); int yes = Int(0), no = Int(1);
        var then = Body(name + ".then", Array.Empty<(string, int, int[])>(), b => Results(b.Inline(yes, given))); var other = Body(name + ".else", Array.Empty<(string, int, int[])>(), b => Results(b.Inline(no, given)));
        Add("If", new[] { In(0) }, Outs()); With(("then_branch", then), ("else_branch", other));
    }

    /// <summary>The condition is asked before every step, the first one too: once here, then at the end of the body for the step after it.</summary>
    private void While()
    {
        int condition = Int(0), step = Int(1); string name = Temporary(); var given = All(); string first = Inline(condition, given) is [var c] ? c : throw new InvalidDataException("TFLite: a condition with more than one value");
        var states = given.Select((_, k) => ($"{name}.state{k}", InType(k), Dims(k))).ToArray();
        var body = Body(name + ".body", new[] { ($"{name}.step", OnnxDataType.INT64, Array.Empty<int>()), ($"{name}.go", OnnxDataType.BOOL, Array.Empty<int>()) }.Concat(states).ToArray(), b =>
        {
            var next = b.Inline(step, states.Select(s => s.Item1).ToArray()); var results = Results(next);
            return results.Prepend((b.Reshape(b.Inline(condition, next)[0], L()), OnnxDataType.BOOL, Array.Empty<int>())).ToArray();
        });
        Add("Loop", given.Prepend(first).Prepend("").ToArray(), Outs()); With(("body", body));
    }

    // ── Variables ──

    private Kept Variable(string key, string name, int[] shape, int type)
    {
        if (!ReferenceEquals(_graph, _common.Graph)) throw No("a variable in a branch or a loop"); if (_common.Variables.TryGetValue(key, out var have)) return have;
        if (shape.Any(d => d < 0)) throw No($"a variable of the shape [{string.Join(",", shape)}]"); _first.Remove(key, out var first);
        long count = 1; foreach (int d in shape) count = checked(count * d); if (count > 1 << 28) throw new InvalidDataException($"TFLite: '{name}' has {count} values"); if (first != null && first.Length != count) throw new InvalidDataException($"TFLite: '{name}' begins with {first.Length} values, not {count}");
        _graph.Inputs.Add(new GraphValueInfo { Name = name, Shape = shape }); _graph.InitializerDataTypes![name] = type; if (shape.Length == 0) _graph.ScalarTensorNames!.Add(name);
        return _common.Variables[key] = new Kept(name, shape, first);
    }

    private readonly Dictionary<string, float[]> _first = new(StringComparer.Ordinal); private readonly Dictionary<int, string> _handles = new();

    /// <summary>The state input <paramref name="k"/> of a recurrent layer: a tensor the file marks as a variable, or a value like any other.</summary>
    private bool Stays(int k) => Has(k) && _part.Tensors[Tensor(_op.Inputs, k)].IsVariable;
    private Kept StateOf(int k) { int t = Tensor(_op.Inputs, k); return Variable($"tensor {t}", _names[t], Dims(k), InType(k)); }
    private string State(int k, int hidden) => !Has(k) ? "" : Reshape(Stays(k) ? StateOf(k).Now : In(k), L(1, -1, hidden));
    private void Keep(int k, string value) { if (Stays(k)) { var v = StateOf(k); v.Now = Reshape(value, L(v.Shape)); } }

    private string Handle(int k) => _handles.TryGetValue(Tensor(_op.Inputs, k), out var key) ? key : throw No("a variable that comes from elsewhere");
    private void VariableHandle() { int t = Tensor(_op.Outputs, 0); _handles[t] = $"{Text(0)}/{Text(1)}"; _written.Add(t); }
    private string Text(int field) => _options == 0 ? "" : _file.ReadFieldString(_options, field);
    private void ReadVariable() => Do("Identity", new[] { Variable(Handle(0), "variable " + Handle(0), OutDims(), OutType()).Now }, Out());
    private void AssignVariable()
    {
        var v = Variable(Handle(0), "variable " + Handle(0), Dims(1), InType(1)); int now = v.Shape.Length == 0 ? 1 : v.Shape.Aggregate(1, (a, b) => a * b), given = Dims(1).Aggregate(1, (a, b) => a * b);
        if (now != given) throw No($"a variable that changes its shape ([{string.Join(",", v.Shape)}] to [{string.Join(",", Dims(1))}])"); v.Now = In(1);
    }

    /// <summary>The part that runs before the first run gives the variables their first values.</summary>
    private void CallOnce()
    {
        var part = Part(Int(0)); var handles = new Dictionary<int, string>();
        foreach (var op in part.Operators)
        {
            int code = op.OpcodeIndex >= 0 && op.OpcodeIndex < _model.OperatorCodes.Length ? _model.OperatorCodes[op.OpcodeIndex].BuiltinCode : -1; int options = op.BuiltinOptionsOffset; Spend(256);
            if (code == 142) handles[op.Outputs[0]] = options == 0 ? "/" : $"{_file.ReadFieldString(options, 0)}/{_file.ReadFieldString(options, 1)}";
            else if (code == 144 && op.Inputs.Length == 2 && op.Inputs[1] is var t && t >= 0 && t < part.Tensors.Length && IsConstant(_model, part.Tensors[t]) && handles.TryGetValue(op.Inputs[0], out var key))
            {
                if ((_common.Unpacked += _model.ConstantElements(part.Tensors[t]) * 4L) > 16L * _file.Length + (64 << 20)) throw new InvalidDataException("TFLite: the tensors are the same bytes over and over");
                _first[key] = _model.GetTensorData(part.Tensors[t]) ?? throw No("a variable's first value");
            }
            else throw No($"{_model.GetOperatorName(op.OpcodeIndex)} before the first run");
        }
    }

    /// <summary>What every variable is after a run.</summary>
    private void FinishVariables()
    {
        if (_common.Variables.Count == 0 || !ReferenceEquals(_graph, _common.Graph)) return;
        _graph.Variables = new();
        foreach (var v in _common.Variables.Values)
        {
            string? next = v.Now == v.Name ? null : v.Name + "/next"; _graph.Variables.Add(new GraphVariable(v.Name, next, v.Shape, v.Initial)); if (next == null) continue;
            Add("Identity", new[] { v.Now }, new[] { next }); _graph.Outputs.Add(new GraphValueInfo { Name = next, Shape = v.Shape });
        }
    }

    /// <summary>A keyword spotter's layer: every filter keeps the last values it gave, weighs them over time, and some filters together make one output.</summary>
    private void Svdf()
    {
        int filters = Dims(1)[0], memory = Dims(2)[^1], rank = Math.Max(Int(0), 1); if (Dims(1).Length != 2 || memory < 1 || filters % rank != 0) throw new InvalidDataException("TFLite: SVDF with other dimensions");
        string before = Reshape(Stays(4) ? StateOf(4).Now : In(4), L(-1, filters, memory)), fresh = Do("Unsqueeze", new[] { Do("MatMul", new[] { In(0), Turn(In(1), L(1, 0)) }), Ints(2) });
        string window = memory == 1 ? fresh : Do("Concat", new[] { Slice(before, L(1), L(End), L(2)), fresh }, null, ("axis", 2L)); Keep(4, window);
        string y = Do("ReduceSum", new[] { Do("Mul", new[] { window, In(2) }), Ints(2) }, null, ("keepdims", 0L));
        if (rank > 1) y = Do("ReduceSum", new[] { Reshape(y, L(-1, filters / rank, rank)), Ints(2) }, null, ("keepdims", 0L));
        Do(Has(3) ? "Add" : "Identity", Has(3) ? new[] { y, In(3) } : new[] { y }, Into(1));
    }

    // ── Custom operators ──

    private void Custom()
    {
        string name = _model.OperatorCodes[_op.OpcodeIndex].CustomCode;
        switch (name)
        {
            case "TFLite_Detection_PostProcess": Detections(); break;
            case "AudioSpectrogram": Spectrogram(); break;
            case "Mfcc": Cepstrum(); break;
            // what MediaPipe adds for its models of faces, hands and hair. The first three have a struct of TensorFlow Lite as their options: SAME or VALID, steps, window, activation
            case "Convolution2DTransposeBias": BiasedTransposedConvolution(); break;
            case "MaxPoolingWithArgmax2D" or "MaxUnpooling2D":
                {
                    // on the way back MediaPipe works out the range of the activation and never applies it
                    bool back = name == "MaxUnpooling2D"; int activation = back ? 0 : Raw(5); string first = activation == 0 ? Out() : _beforeActivation = Temporary(); _activation = activation;
                    Add(name, back ? new[] { In(0), In(1) } : new[] { In(0) }, back ? new[] { first } : new[] { first, Out(1) }, ("kernel_shape", L(Raw(4), Raw(3))), ("strides", L(Raw(2), Raw(1))), ("same", Same() ? 1L : 0L)); break;
                }
            case "TransformTensorBilinear":
                {
                    var o = Options(); bool middles = Version > 1; var size = middles ? new[] { One(o, "output_height"), One(o, "output_width") } : o.TryGetValue("output_size", out var s) && s.Length == 2 ? s : throw No("no output_size");
                    Do(name, new[] { In(0), In(1) }, Out(), ("size", L((long)size[0], (long)size[1])), ("middles", middles ? 1L : 0L)); break;
                }
            case "TransformLandmarks": MovedPoints(); break;
            case "Landmarks2TransformMatrix": BoxMatrix(); break;
            case "Resampler": Do(name, new[] { In(0), In(1) }, Out()); break;
            default: throw No("this operator");
        }
    }

    private int Version => _model.OperatorCodes[_op.OpcodeIndex].Version;

    /// <summary>Number <paramref name="k"/> of the options of a custom operator that writes a C struct of 4-byte numbers there.</summary>
    private int Raw(int k)
    {
        int vector = _op.CustomOptionsOffset; if (vector == 0 || _file.VectorLength(vector) < 4 * (k + 1)) throw new InvalidDataException($"TFLite: {_model.GetOperatorName(_op.OpcodeIndex)} without its options"); return _file.ReadInt32(vector + 4 + 4 * k);
    }

    private bool Same() => Raw(0) switch { 1 => true, 2 => false, var p => throw No($"the padding {p}") };

    private void BiasedTransposedConvolution()
    {
        int[] w = Dims(1), x = Dims(0); if (w.Length != 4 || x.Length != 4) throw new InvalidDataException("TFLite: Convolution2DTransposeBias of something other than pictures");
        long[] stride = L(Raw(2), Raw(1)), pads = new long[4]; if (stride[0] < 1 || stride[1] < 1) throw No("steps of 0");
        for (int d = 0; d < 2 && Same(); d++) { long all = Math.Max(0, w[1 + d] - (x[1 + d] - 1) % stride[d] - 1); pads[d] = all / 2; pads[2 + d] = all - all / 2; }
        Turn(Do("ConvTranspose", new[] { Turn(In(0), L(0, 3, 1, 2)), Turn(In(1), L(3, 0, 1, 2)), In(2) }, null, ("strides", stride), ("pads", pads)), L(0, 2, 3, 1), Out());
    }

    /// <summary>Points moved by a matrix: x and y by its first two rows, z stays.</summary>
    private void MovedPoints()
    {
        var o = Options(); int d = Version > 1 ? Dims(0)[^1] : (int)One(o, "dimensions"); double scale = Version > 1 ? 1 : One(o, "scale"); if (d is not (2 or 3) || Dims(0)[^1] % d != 0) throw No($"points of {d} coordinates");
        string points = Reshape(In(0), L(-1, d)), matrix = Reshape(Slice(Reshape(In(1), L(-1)), L(0), L(8), L(0)), L(2, 4)), shift = Reshape(Slice(matrix, L(3), L(4), L(1)), L(1, 2)); if (scale != 1) shift = Do("Mul", new[] { shift, Number(scale) });
        string moved = Do("Add", new[] { Do("MatMul", new[] { Slice(points, L(0), L(2), L(1)), Turn(Slice(matrix, L(0), L(2), L(1)), L(1, 0)) }), shift });
        Reshape(d == 2 ? moved : Do("Concat", new[] { moved, Slice(points, L(2), L(3), L(1)) }, null, ("axis", 1L)), L(OutDims()), Out());
    }

    /// <summary>From the points of a face to the matrix that cuts the box around some of them out of a feature map.</summary>
    private void BoxMatrix()
    {
        var o = Options(); bool first = Version < 2; long N(string name) => (long)One(o, name); long[] Two(string name) => o.TryGetValue(name, out var v) && v.Length == 2 ? L((long)v[0], (long)v[1]) : throw No($"no {name}");
        var points = o.TryGetValue(first ? "subset" : "subset_idxs", out var which) ? Array.ConvertAll(which, v => (long)v) : throw No("no points");
        if (first)
        {
            if (N("dimensions") != 3) throw No("points of another kind than (x, y, z)"); long[] from = Two("input_hw"), to = Two("output_hw"); double size = One(o, "bbox_size_multiplier");
            Do("Landmarks2TransformMatrix", new[] { In(0) }, Out(), ("version", 1L), ("points", points), ("left", N("left_rotation_idx")), ("right", N("right_rotation_idx")), ("in_height", from[0]), ("in_width", from[1]), ("out_height", to[0]), ("out_width", to[1]),
                ("range", N("landmarks_range")), ("scale_x", (float)size), ("scale_y", (float)size));
        }
        else Do("Landmarks2TransformMatrix", new[] { In(0) }, Out(), ("version", 2L), ("points", points), ("left", N("left_rotation_idx")), ("right", N("right_rotation_idx")), ("out_height", N("output_height")), ("out_width", N("output_width")),
            ("target", (float)One(o, "target_rotation_radians")), ("scale_x", (float)One(o, "scale_x")), ("scale_y", (float)One(o, "scale_y")));
    }

    private static double One(Dictionary<string, double[]> options, string name, double otherwise = 0) => options.TryGetValue(name, out var v) && v.Length == 1 ? v[0] : otherwise;

    /// <summary>The numbers and lists of numbers in the options of a custom operator, a FlexBuffer with a map: values and their kinds, the names in a list of their own, every place counted backwards from where it is named.</summary>
    private Dictionary<string, double[]> Options()
    {
        int vector = _op.CustomOptionsOffset; var found = new Dictionary<string, double[]>(StringComparer.Ordinal); if (vector == 0 || _file.VectorLength(vector) == 0) return found; int start = vector + 4, end = start + _file.VectorLength(vector);
        int At(long place, int wide) => place >= start && place + wide <= end ? (int)place : throw new InvalidDataException("TFLite: options that end outside themselves");
        long U(long place, int wide) { int at = At(place, wide); long v = 0; for (int b = wide - 1; b >= 0; b--) v = v << 8 | _file.ReadByte(at + b); return v; }
        double Read(long place, int wide, int kind) => kind switch
        {
            1 => U(place, wide) << (64 - 8 * wide) >> (64 - 8 * wide), 3 => wide switch { 4 => BitConverter.Int32BitsToSingle((int)U(place, 4)), 8 => BitConverter.Int64BitsToDouble(U(place, 8)), 2 => (double)BitConverter.Int16BitsToHalf((short)U(place, 2)), _ => 0 }, _ => U(place, wide),
        };
        int root = (int)U(end - 1L, 1), packed = (int)U(end - 2L, 1), w = 1 << (packed & 3); if (packed >> 2 != 9 || root is not (1 or 2 or 4 or 8)) throw new InvalidDataException("TFLite: options that are no map");
        long map = end - 2L - root; map -= U(map, root); long count = U(map - w, w), keyWide = U(map - 2L * w, w), keys = map - 3L * w; keys -= U(keys, w); if (count > 1024 || keyWide is not (1 or 2 or 4 or 8)) throw new InvalidDataException("TFLite: options that are no map");
        for (int i = 0; i < count; i++)
        {
            long key = keys + i * keyWide; key -= U(key, (int)keyWide); var name = new System.Text.StringBuilder(); for (long c; name.Length < 256 && (c = U(key + name.Length, 1)) != 0;) name.Append((char)c);
            long value = map + (long)i * w; int type = (int)U(map + count * w + i, 1), kind = type >> 2;
            if (kind is 1 or 2 or 3 or 26) found[name.ToString()] = new[] { Read(value, w, kind) }; else if (kind is 6 or 7 or 8) found[name.ToString()] = new[] { Read(value - U(value, w), 1 << (type & 3), kind - 5) };
            else if (kind is 11 or 12 or 13)        // a list: how many there are stands in front of the first
            {
                int each = 1 << (type & 3); long list = value - U(value, w), many = U(list - each, each); if (many < 0 || many > (end - list) / each) throw new InvalidDataException("TFLite: options that end outside themselves");
                Spend(8 * many); var all = new double[many]; for (int k = 0; k < all.Length; k++) all[k] = Read(list + (long)k * each, each, kind - 10); found[name.ToString()] = all;
            }
        }
        return found;
    }

    /// <summary>The end of an SSD detector: boxes from their anchors, the best classes, no two boxes over the same thing.</summary>
    private void Detections()
    {
        var o = Options(); double Of(string name, double other = 0) => One(o, name, other); float F(string name) => (float)Of(name);
        int most = (int)Of("max_detections"), each = (int)Of("max_classes_per_detection"), classes = (int)Of("num_classes"), n = Dims(0)[1], all = Dims(1)[^1]; if (Dims(0).Length != 3 || Dims(0)[0] != 1 || Dims(1).Length != 3 || Dims(0)[2] < 4 || most < 1 || most > 1 << 16 || each < 1 || classes < 1 || classes > all) throw new InvalidDataException("TFLite: TFLite_Detection_PostProcess with other dimensions");
        if (each > classes) throw No("more classes a box than there are"); bool regular = Of("use_regular_nms") != 0;
        string codes = Reshape(In(0), L(n, -1)), anchors = Reshape(In(2), L(n, 4)); string Columns(string x, long from, long to) => Slice(x, L(from), L(to), L(1));
        string size = Columns(anchors, 2, 4), middle = Do("Add", new[] { Do("Mul", new[] { Do("Div", new[] { Columns(codes, 0, 2), Constant(new[] { 2 }, new[] { F("y_scale"), F("x_scale") }) }), size }), Columns(anchors, 0, 2) });
        string half = Do("Mul", new[] { Do("Mul", new[] { Do("Exp", new[] { Do("Div", new[] { Columns(codes, 2, 4), Constant(new[] { 2 }, new[] { F("h_scale"), F("w_scale") }) }) }), size }), Number(.5) });
        string boxes = Do("Concat", new[] { Do("Sub", new[] { middle, half }), Do("Add", new[] { middle, half }) }, null, ("axis", 1L)), scores = Slice(Reshape(In(1), L(n, all)), L(all - classes), L(all), L(1));
        // here a score that only reaches the threshold counts
        string overlap = Constant(new[] { 1 }, new[] { F("nms_iou_threshold") }), least = Constant(new[] { 1 }, new[] { MathF.BitDecrement(F("nms_score_threshold")) });
        (string Values, string Places) Best(string x, long k, long axis) { string v = Temporary(), i = Temporary(); Add("TopK", new[] { x, Ints(k) }, new[] { v, i }, ("axis", axis)); return (v, i); }
        string Chosen(string s, long k) => Do("NonMaxSuppression", new[] { Do("Unsqueeze", new[] { boxes, Ints(0) }), s, Ints(k), overlap, least }); string Column(string x, long k) => Reshape(Slice(x, L(k), L(k + 1), L(1)), L(-1));
        string Longer(string x, long rows, params long[] row) => Do("Concat", new[] { x, Constant(row.Prepend(rows).Select(d => (int)d).ToArray(), new float[rows * row.Aggregate(1L, (a, b) => a * b)]) }, null, ("axis", 0L));
        string Real(string x) => Do("Cast", new[] { x }, null, ("to", OnnxDataType.FLOAT)); long total = (long)most * each; string where, what, sure, count;
        if (regular)
        {
            long perClass = Math.Min((long)Of("detections_per_class", 100), most); string rows = Chosen(Do("Unsqueeze", new[] { Turn(scores, L(1, 0)), Ints(0) }), perClass), box = Column(rows, 2), kind = Column(rows, 1); total = most;
            string score = Reshape(Do("GatherND", new[] { scores, Do("Concat", new[] { Reshape(box, L(-1, 1)), Reshape(kind, L(-1, 1)) }, null, ("axis", 1L)) }), L(-1));
            var (value, place) = Best(Do("Concat", new[] { score, Constant(new[] { most }, Enumerable.Repeat(-1f, most).ToArray()) }, null, ("axis", 0L)), most, 0);        // behind them all what stands for no box
            where = Do("Gather", new[] { Longer(Reshape(Do("Gather", new[] { boxes, box }, null, ("axis", 0L)), L(-1, 4)), most, 4), place }, null, ("axis", 0L)); what = Do("Gather", new[] { Longer(Real(kind), most), place }, null, ("axis", 0L));
            sure = Do("Max", new[] { value, Number(0) }); count = Do("Min", new[] { Real(Do("Size", new[] { box })), Number(most) });
        }
        else
        {
            var (value, kind) = Best(scores, each, 1); string box = Column(Chosen(Reshape(Columns(value, 0, 1), L(1, 1, n)), most), 2); count = Real(Do("Size", new[] { box }));
            string again = each == 1 ? box : Reshape(Do("Expand", new[] { Do("Unsqueeze", new[] { box, Ints(1) }), Ints(1, each) }), L(-1));
            string First(string x, params long[] row) => Slice(Longer(x, total, row), L(0), L(total), L(0));
            where = First(Reshape(Do("Gather", new[] { boxes, again }, null, ("axis", 0L)), L(-1, 4)), 4); what = First(Reshape(Do("Gather", new[] { Real(kind), box }, null, ("axis", 0L)), L(-1))); sure = First(Reshape(Do("Gather", new[] { value, box }, null, ("axis", 0L)), L(-1)));
        }
        Reshape(where, L(1, total, 4), Out(0)); Reshape(what, L(1, total), Out(1)); Reshape(sure, L(1, total), Out(2)); Reshape(count, L(1), Out(3));
    }
}
