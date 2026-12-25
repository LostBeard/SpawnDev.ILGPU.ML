using System.Text.Json;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Onnx;

namespace SpawnDev.ILGPU.ML.TFLite;

/// <summary>
/// Turns the operators of a TensorFlow Lite file into nodes of the graph, with ONNX's operators. An operator without a translation is refused by name: a model with a hole in it gives numbers that look like results.
/// <para>Quantized values are real numbers in the graph. Behind every operator they are rounded and cut off to what the file's integers can hold (<c>QuantizeLinear</c>, <c>DequantizeLinear</c>), which is part of the model: an
/// activation such as RELU6 often stands in the file only as that range. The inputs and outputs of the whole model are the file's integers, as TensorFlow Lite's interpreter takes and gives them.</para>
/// <para>Images stay channels last. The results are held against TensorFlow Lite's own (<c>MLTestBase.TFLiteOpsTests</c>, tools/gen_tflite_ops.py).</para>
/// </summary>
internal sealed partial class TFLiteOperators : NodeWriter
{
    private readonly TFLiteModel _model; private readonly TFLiteSubGraph _part;
    private readonly FlatBufferReader _file; private readonly string[] _names, _values; private readonly HashSet<int> _outputs = new(); private readonly List<(int Tensor, string Raw)> _toRound = new(); private readonly HashSet<int> _written = new();
    private TFLiteOperator _op = null!; private int _code, _options, _temporaries, _activation; private string _beforeActivation = "", _front = ""; private readonly Common _common;

    /// <param name="names">A name of its own for every tensor.</param>
    public TFLiteOperators(TFLiteModel model, TFLiteSubGraph part, ModelGraph graph, Dictionary<string, float[]> weights, string[] names) : this(model, part, graph, weights, names, new Common(graph)) => _outputs.UnionWith(part.Outputs);

    private TFLiteOperators(TFLiteModel model, TFLiteSubGraph part, ModelGraph graph, Dictionary<string, float[]> weights, string[] names, Common common) : base(graph, weights)
    {
        _common = common;
        _model = model; _part = part; _file = model.Reader; _names = names; _values = (string[])names.Clone();
        if (common.Depth > 0 || common.Bodies > 0) Spend(16L * names.Length);          // each part of the file, and each body, has its own table of types
        for (int i = 0; i < names.Length; i++)
        {
            var t = part.Tensors[i]; if (t.Shape.Length > MostSides) throw new InvalidDataException($"TFLite: '{t.Name}' has {t.Shape.Length} dimensions");
            if (Known(t.Type)) graph.InitializerDataTypes![names[i]] = TypeOf(t); if (t.Shape.Length == 0) graph.ScalarTensorNames!.Add(names[i]);
        }
    }

    /// <summary>Whether the graph can hold values of the type. A tensor of text or complex numbers is refused where an operator uses it.</summary>
    private static bool Known(TFLiteTensorType type) => TFLiteModel.BytesOf(type, 1) > 0;

    /// <summary>The ONNX type of a tensor's values in the graph.</summary>
    internal static int TypeOf(TFLiteTensor t) => TFLiteModel.IsQuantized(t) ? OnnxDataType.FLOAT : t.Type switch
    {
        TFLiteTensorType.Int8 => OnnxDataType.INT8, TFLiteTensorType.UInt8 => OnnxDataType.UINT8, TFLiteTensorType.Int16 => OnnxDataType.INT16, TFLiteTensorType.UInt16 => OnnxDataType.UINT16, TFLiteTensorType.Int32 => OnnxDataType.INT32,
        TFLiteTensorType.UInt32 => OnnxDataType.UINT32, TFLiteTensorType.Int64 => OnnxDataType.INT64, TFLiteTensorType.UInt64 => OnnxDataType.UINT64, TFLiteTensorType.Bool => OnnxDataType.BOOL, TFLiteTensorType.Int4 => OnnxDataType.INT4,
        TFLiteTensorType.UInt4 => OnnxDataType.UINT4, TFLiteTensorType.Int2 => OnnxDataType.INT4, TFLiteTensorType.Float32 or TFLiteTensorType.Float16 or TFLiteTensorType.BFloat16 or TFLiteTensorType.Float64 => OnnxDataType.FLOAT,
        _ => throw new NotSupportedException($"TFLite: '{t.Name}' has values of the type {t.Type}"),
    };

    // ── Reading the operator ──

    private NotSupportedException No(string what) => new($"TFLite: {_model.GetOperatorName(_op.OpcodeIndex)} ('{(_op.Outputs.Length > 0 && _op.Outputs[0] >= 0 && _op.Outputs[0] < _names.Length ? _names[_op.Outputs[0]] : "no output")}'): {what} is not supported");
    private int Tensor(int[] list, int k) => k < list.Length && list[k] >= 0 && list[k] < _names.Length ? list[k] : throw new InvalidDataException($"TFLite: {_model.GetOperatorName(_op.OpcodeIndex)} has no tensor {k}");
    private bool Has(int k) => k < _op.Inputs.Length && _op.Inputs[k] >= 0;
    private string In(int k) => InType(k) != 0 ? _values[_op.Inputs[k]] : "";
    private int[] Dims(int k) => _part.Tensors[Tensor(_op.Inputs, k)].Shape;
    private int[] OutDims(int k = 0) => _part.Tensors[Tensor(_op.Outputs, k)].Shape;
    private int InType(int k) => TypeOf(_part.Tensors[Tensor(_op.Inputs, k)]);
    private int OutType(int k = 0) => TypeOf(_part.Tensors[Tensor(_op.Outputs, k)]);
    private bool Whole(int type) => type != OnnxDataType.FLOAT;

    private int Int(int field, int value = 0) => _options == 0 ? value : _file.ReadFieldInt32(_options, field, value);
    private int Small(int field, byte value = 0) => _options == 0 ? value : _file.ReadFieldByte(_options, field, value);
    private float Real(int field, float value = 0) => _options == 0 ? value : _file.ReadFieldFloat(_options, field, value);
    private long[]? IntList(int field)
    {
        int at = _options == 0 ? 0 : _file.ReadFieldOffset(_options, field); if (at == 0) return null;
        int n = _file.VectorLength(at); if (n > MostSides) throw new InvalidDataException($"TFLite: a shape of {n} sides");
        var list = new long[n]; for (int i = 0; i < n; i++) list[i] = _file.VectorInt32(at, i); return list;
    }

    /// <summary>The numbers of a constant input that stands for a shape, axes or the like; null when it is no constant.</summary>
    private float[]? Few(int k)
    {
        var t = _part.Tensors[Tensor(_op.Inputs, k)]; int n = _model.ConstantElements(t);
        if (n > MostSides) throw new InvalidDataException($"TFLite: '{t.Name}' has {n} values, and stands for a shape");
        return n == 0 ? t.Shape.Contains(0) && t.BufferIndex > 0 ? Array.Empty<float>() : null : _model.GetTensorData(t);
    }
    private long[]? FewInts(int k) => Few(k) is { } v ? Array.ConvertAll(v, x => (long)x) : null;
    private long[] Known(int k, string what) => FewInts(k) ?? throw No($"{what} that only the run knows");

    private static int Axis(long axis, int rank) => (int)(axis < 0 ? axis + rank : axis) is var a && a >= 0 && a < Math.Max(rank, 1) ? a : throw new InvalidDataException($"TFLite: axis {axis} of {rank} dimensions");

    /// <summary>Entries of a file's lists may point at the same tables, so that a small file asks for a graph without end.</summary>
    internal override void Spend(long bytes) { if ((_common.Spent += bytes) > 8L * _file.Length + (1 << 22)) throw new InvalidDataException("TFLite: the same operators over and over"); }

    // ── Writing nodes ──

    protected override string Temporary() { string name = $"{_front}{_names[Tensor(_op.Outputs, 0)]}/{_code}.{_temporaries++}"; Spend(2 * name.Length + 64); return name; }

    /// <summary>The name an operator writes its output to. A quantized one is rounded behind it.</summary>
    private string Out(int k = 0)
    {
        if (k < _op.Outputs.Length && _op.Outputs[k] < 0) return "";
        int t = Tensor(_op.Outputs, k); _ = OutType(k); if (!_written.Add(t)) throw new InvalidDataException($"TFLite: two operators write '{_names[t]}'");
        if (!TFLiteModel.IsQuantized(_part.Tensors[t]) || !_outputs.Contains(t) && KeepsValues(t)) return _values[t];
        string raw = Temporary(); _toRound.Add((t, raw)); return raw;
    }

    /// <summary>The same for an operator with an activation in the option <paramref name="field"/>, which follows it.</summary>
    private string Into(int field) => (_activation = Small(field)) == 0 ? Out() : _beforeActivation = Temporary();

    /// <summary>Operators that only move values: with the same scale on both sides nothing is left to round.</summary>
    private bool KeepsValues(int output)
    {
        if (_code is not (2 or 5 or 17 or 22 or 26 or 34 or 36 or 37 or 38 or 39 or 43 or 45 or 49 or 60 or 64 or 65 or 69 or 70 or 83 or 88 or 100 or 102 or 105 or 107 or 112 or 123 or 130 or 151) || _code is 2 or 17 && Small(_code == 2 ? 1 : 5) != 0) return false;
        var q = _part.Tensors[output].Quantization!;
        foreach (int i in _op.Inputs)
            if (i >= 0 && i < _names.Length && TFLiteModel.IsQuantized(_part.Tensors[i]) && _part.Tensors[i].Quantization is var other && !(other!.Scale!.SequenceEqual(q.Scale!) && (other.ZeroPoint ?? new long[1]).SequenceEqual(q.ZeroPoint ?? new long[1]))) return false;
        return true;
    }

    private (string Scale, string Zero) Grid(TFLiteTensor t)
    {
        if (t.Quantization!.Scale!.Length != 1) throw No($"a scale per channel on '{t.Name}', which is no constant,");
        int type = t.Type switch { TFLiteTensorType.Int8 => OnnxDataType.INT8, TFLiteTensorType.UInt8 => OnnxDataType.UINT8, TFLiteTensorType.Int16 => OnnxDataType.INT16, TFLiteTensorType.UInt16 => OnnxDataType.UINT16, TFLiteTensorType.Int32 => OnnxDataType.INT32, _ => throw No($"the quantized type {t.Type} of '{t.Name}'") };
        return (Number(t.Quantization.Scale[0]), Number(t.Quantization.ZeroPoint is { Length: > 0 } z ? z[0] : 0, type));
    }

    // ── The graph's ends ──

    /// <summary>An input of the model: its integers become real numbers.</summary>
    public void Input(int tensor)
    {
        var t = _part.Tensors[tensor]; if (!TFLiteModel.IsQuantized(t)) return;
        _op = new TFLiteOperator { Outputs = new[] { tensor } }; _code = -1; _temporaries = 0; var (scale, zero) = Grid(t); _graph.InitializerDataTypes![_names[tensor]] = _graph.InitializerDataTypes[zero];
        _values[tensor] = Do("DequantizeLinear", new[] { _names[tensor], scale, zero }, _names[tensor] + "/real");
    }

    /// <summary>After the last operator: an output that no operator writes under its name is what it stands for.</summary>
    public void Finish()
    {
        foreach (int t in _outputs) if (t >= 0 && t < _names.Length && !_written.Contains(t) && _values[t] != _names[t] && _values[t] != _names[t] + "/real") Add("Identity", new[] { _values[t] }, new[] { _names[t] });
        FinishVariables();
    }

    /// <summary>One operator of the file.</summary>
    public void Convert(TFLiteOperator op)
    {
        _op = op; _code = op.OpcodeIndex >= 0 && op.OpcodeIndex < _model.OperatorCodes.Length ? _model.OperatorCodes[op.OpcodeIndex].BuiltinCode : throw new InvalidDataException($"TFLite: operator code {op.OpcodeIndex}");
        _options = op.BuiltinOptionsOffset; _temporaries = 0; _activation = 0; _toRound.Clear(); Spend(256 + 16L * (op.Inputs.Length + op.Outputs.Length) + op.Outputs.Sum(i => i >= 0 && i < _names.Length ? 2L * _names[i].Length : 0));
        Translate();
        if (_activation != 0)
        {
            string x = _beforeActivation, y = Out();
            switch (_activation)
            {
                case 1: Do("Relu", new[] { x }, y); break;
                case 2: Do("Clip", new[] { x }, y, ("min", -1.0), ("max", 1.0)); break;
                case 3: Do("Clip", new[] { x }, y, ("min", 0.0), ("max", 6.0)); break;
                case 4: Do("Tanh", new[] { x }, y); break;
                default: throw No($"the activation {(_activation == 5 ? "SIGN_BIT" : _activation)}");
            }
        }
        foreach (var (t, raw) in _toRound)
        {
            var (scale, zero) = Grid(_part.Tensors[t]); string codes = _names[t]; int type = _graph.InitializerDataTypes![zero];
            if (_outputs.Contains(t)) { _values[t] = _names[t] + "/real"; _graph.InitializerDataTypes[codes] = type; } else codes = Temporary();
            Do("QuantizeLinear", new[] { raw, scale, zero }, codes); Do("DequantizeLinear", new[] { codes, scale, zero }, _values[t]);
        }
    }

    // ── The operators ──

    private void Translate()
    {
        switch (_code)
        {
            // element by element
            case 0: Do("Add", new[] { In(0), In(1) }, Into(0)); break;
            case 41: Do("Sub", new[] { In(0), In(1) }, Into(0)); break;
            case 18: Do("Mul", new[] { In(0), In(1) }, Into(0)); break;
            case 42: Do("Div", new[] { In(0), In(1) }, Into(0)); break;
            case 8: One("Floor"); break;
            case 14: One("Sigmoid"); break;
            case 19: One("Relu"); break;
            case 20: One("Clip", ("min", -1.0), ("max", 1.0)); break;
            case 21: One("Clip", ("min", 0.0), ("max", 6.0)); break;
            case 152: One("Clip", ("min", 0.0), ("max", 1.0)); break;
            case 28: One("Tanh"); break;
            case 47: One("Exp"); break;
            case 59: One("Neg"); break;
            case 66: One("Sin"); break;
            case 73: One("Log"); break;
            case 75: One("Sqrt"); break;
            case 76: Do("Reciprocal", new[] { Do("Sqrt", new[] { In(0) }) }, Out()); break;
            case 92: Do("Mul", new[] { In(0), In(0) }, Out()); break;
            case 101: One("Abs"); break;
            case 104: One("Ceil"); break;
            case 108: One("Cos"); break;
            case 111: One("Elu"); break;
            case 116: One("Round"); break;
            case 117: One("HardSwish"); break;
            case 150: One("Gelu", ("approximate", Small(0) != 0 ? "tanh" : "none")); break;
            case 158: One("Sign"); break;
            case 98: One("LeakyRelu", ("alpha", Real(0))); break;
            case 54: Do("PRelu", new[] { In(0), In(1) }, Out()); break;
            case 55: Do("Max", new[] { In(0), In(1) }, Out()); break;
            case 57: Do("Min", new[] { In(0), In(1) }, Out()); break;
            case 78: Do("Pow", new[] { In(0), In(1) }, Out()); break;
            case 99: { string d = Do("Sub", new[] { In(0), In(1) }); Do("Mul", new[] { d, d }, Out()); break; }
            case 106: Do("Sum", All(), Out()); break;
            case 58: Do("Less", new[] { In(0), In(1) }, Out()); break;
            case 61: Do("Greater", new[] { In(0), In(1) }, Out()); break;
            case 62: Do("GreaterOrEqual", new[] { In(0), In(1) }, Out()); break;
            case 63: Do("LessOrEqual", new[] { In(0), In(1) }, Out()); break;
            case 71: Do("Equal", new[] { In(0), In(1) }, Out()); break;
            case 72: Do("Not", new[] { Do("Equal", new[] { In(0), In(1) }) }, Out()); break;
            case 84: Do("Or", new[] { In(0), In(1) }, Out()); break;
            case 86: Do("And", new[] { In(0), In(1) }, Out()); break;
            case 87: One("Not"); break;
            case 160: Do("BitwiseXor", new[] { In(0), In(1) }, Out()); break;
            case 159: One("BitCast", ("to", OutType())); break;
            case 161: { string by = Do("Pow", new[] { Number(2, InType(0)), In(1) }); Floored(In(0), by, Out()); break; }
            case 90: if (Whole(InType(0))) Floored(In(0), In(1), Out()); else Do("Floor", new[] { Do("Div", new[] { In(0), In(1) }) }, Out()); break;
            case 95:
                if (Whole(InType(0))) Do("Mod", new[] { In(0), In(1) }, Out());
                else FloorMod(In(0), In(1), Out());
                break;
            case 156: Atan2(In(0), In(1), Out()); break;
            case 53:
                if (OutType() == InType(0)) One("Identity"); else One("Cast", ("to", OutType()));
                break;
            case 6 or 114 or 124:       // DEQUANTIZE, QUANTIZE, DENSIFY: the graph has the real numbers already, and rounds an output with a scale
                if (TFLiteModel.IsQuantized(_part.Tensors[Tensor(_op.Outputs, 0)]) || _outputs.Contains(_op.Outputs[0])) One("Identity"); else { _written.Add(_op.Outputs[0]); _values[_op.Outputs[0]] = In(0); }
                break;
            case 80: FakeQuant(); break;
            case 64 or 123:
                {
                    string condition = In(0); int rows = Dims(0).Length, rank = Dims(1).Length;
                    if (_code == 64 && rows == 1 && rank > 1) condition = Reshape(condition, L(-1).Concat(Enumerable.Repeat(1L, rank - 1)).ToArray());      // one a row
                    Do("Where", new[] { condition, In(1), In(2) }, Out()); break;
                }

            case 163: Do("Add", new[] { In(0), In(1) }, Out()); break;
            case 165: Do("Mul", new[] { In(0), In(1) }, Out()); break;
            case 166: Do("Max", new[] { In(0), In(1) }, Out()); break;
            case 181: Do("Min", new[] { In(0), In(1) }, Out()); break;
            case 207: Do("BitShift", new[] { In(0), In(1) }, Out(), ("direction", "LEFT")); break;

            // complex numbers
            case 131: Fourier(); break;
            case 133: PartOf(1); break;
            case 134: PartOf(0); break;
            case 135: Do("ReduceL2", new[] { Complex(0), Ints(-1) }, Out(), ("keepdims", 0L)); break;

            // convolutions, pools, pictures
            case 1 or 12 or 17:
                {
                    var window = new (string, object)[] { ("kernel_shape", L(Int(4), Int(3))), ("strides", L(Int(2), Int(1))), ("auto_pad", Small(0) == 0 ? "SAME_UPPER" : "VALID"), ("_data_format", "NHWC") };
                    if (_code == 12) Do("Sqrt", new[] { Do("AveragePool", new[] { Do("Mul", new[] { In(0), In(0) }) }, null, window) }, Into(5)); else Do(_code == 1 ? "AveragePool" : "MaxPool", new[] { In(0) }, Into(5), window);
                    break;
                }
            case 3 or 4: Convolution(); break;
            case 132: Convolution3D(); break;
            case 67 or 141: TransposedConvolution(); break;
            case 13:
                {
                    int size = 2 * Int(0) + 1; string x = Turn(In(0), L(0, 3, 1, 2));       // ONNX divides alpha by the number of channels it looks at
                    Turn(Do("LRN", new[] { x }, null, ("size", size), ("alpha", Real(2) * size), ("beta", Real(3)), ("bias", Real(1))), L(0, 2, 3, 1), Out()); break;
                }
            case 23 or 97:
                {
                    int[] x = Dims(0), y = OutDims(); if (x.Length != 4) throw No("anything but pictures"); var size = FewInts(1); bool corners = Small(_code == 23 ? 2 : 0) != 0, centers = Small(_code == 23 ? 3 : 1) != 0;
                    if (corners && centers) throw No("align_corners together with half_pixel_centers");
                    string where = corners ? "align_corners" : centers ? "half_pixel" : "asymmetric", sizes = size != null ? Ints(x[0], size[0], size[1], x[3]) : Do("Concat", new[] { Ints(x[0]), Do("Cast", new[] { In(1) }, null, ("to", OnnxDataType.INT64)), Ints(x[3]) }, null, ("axis", 0L));
                    if (_code == 23) Do("Resize", new[] { In(0), "", "", sizes }, Out(), ("mode", "linear"), ("coordinate_transformation_mode", where));
                    else Do("Resize", new[] { In(0), "", "", sizes }, Out(), ("mode", "nearest"), ("coordinate_transformation_mode", where), ("nearest_mode", corners || centers ? "round_prefer_ceil" : "floor"));
                    break;
                }
            case 5:
                {
                    int[] x = Dims(0); long b = Int(0); if (b < 1 || x.Length != 4 || x[3] % (b * b) != 0) throw No($"blocks of {b}"); long depth = x[3] / (b * b);
                    Reshape(Turn(Reshape(In(0), L(x[0], x[1], x[2], b, b, depth)), L(0, 1, 3, 2, 4, 5)), L(x[0], x[1] * b, x[2] * b, depth), Out()); break;
                }
            case 26:
                {
                    int[] x = Dims(0); long b = Int(0); if (b < 1 || x.Length != 4 || x[1] % b != 0 || x[2] % b != 0) throw No($"blocks of {b}");
                    Reshape(Turn(Reshape(In(0), L(x[0], x[1] / b, b, x[2] / b, b, x[3])), L(0, 1, 3, 2, 4, 5)), L(x[0], x[1] / b, x[2] / b, b * b * x[3]), Out()); break;
                }
            case 37 or 38: Blocks(_code == 38); break;

            // matrices, normalisation
            case 9: FullyConnected(); break;
            case 126:
                {
                    string Side(int k, int field) { int n = Dims(k).Length; return Small(field) == 0 ? In(k) : Turn(In(k), Enumerable.Range(0, n).Select(i => (long)(i < n - 2 ? i : 2 * n - 3 - i)).ToArray()); }
                    Do("MatMul", new[] { Side(0, 0), Side(1, 1) }, Out()); break;
                }
            case 7: Gather(In(1), In(0), 0, Dims(0)); break;
            case 11: Do("Div", new[] { In(0), Do("Max", new[] { Do("ReduceL2", new[] { In(0), Ints(-1) }, null, ("keepdims", 1L)), Number(1e-6) }) }, Into(0)); break;
            case 25:
                {
                    float beta = Real(0, _options == 0 ? 1 : 0);
                    Do("Softmax", new[] { beta == 1 ? In(0) : Do("Mul", new[] { In(0), Number(beta) }) }, Out(), ("axis", -1L)); break;
                }
            case 50: One("LogSoftmax", ("axis", -1L)); break;

            // shapes
            case 2: Do("Concat", All(), Into(1), ("axis", Int(0))); break;
            case 22:
                {
                    var shape = Has(1) ? FewInts(1) : null;
                    if (shape == null && Has(1)) Do("Reshape", new[] { In(0), In(1) }, Out(), ("allowzero", 1L)); else Reshape(In(0), shape ?? IntList(0) ?? L(OutDims()), Out());
                    break;
                }
            case 43: { var axes = IntList(0); Do("Squeeze", axes is { Length: > 0 } ? new[] { In(0), Ints(axes) } : new[] { In(0) }, Out()); break; }
            case 70: Do("Unsqueeze", new[] { In(0), Ints(Known(1, "an axis")) }, Out()); break;
            case 39: Turn(In(0), Known(1, "a permutation"), Out()); break;
            case 83: Do("Concat", All().Select(x => Do("Unsqueeze", new[] { x, Ints(Int(1)) })).ToArray(), Out(), ("axis", Int(1))); break;
            case 88:
                {
                    var parts = _op.Outputs.Select(_ => Temporary()).ToArray(); Add("Split", new[] { In(0) }, parts, ("axis", Int(1)), ("num_outputs", parts.Length));
                    for (int k = 0; k < parts.Length; k++) if (_op.Outputs[k] >= 0) Do("Squeeze", new[] { parts[k], Ints(Int(1)) }, Out(k));
                    break;
                }
            case 49: Add("Split", new[] { In(1) }, Enumerable.Range(0, _op.Outputs.Length).Select(Out).ToArray(), ("axis", Known(0, "an axis")[0]), ("num_outputs", _op.Outputs.Length)); break;
            case 102:
                {
                    int axis = Axis(Known(2, "an axis")[0], Dims(0).Length); var sizes = Known(1, "sizes"); int open = Array.IndexOf(sizes, -1); if (open >= 0) sizes[open] = Dims(0)[axis] - (sizes.Sum() + 1);
                    Add("Split", new[] { In(0), Ints(sizes) }, Enumerable.Range(0, _op.Outputs.Length).Select(Out).ToArray(), ("axis", axis)); break;
                }
            case 45: StridedSlice(); break;
            case 65:
                {
                    var from = FewInts(1); var size = FewInts(2); int rank = Dims(0).Length; var axes = Ints(Enumerable.Range(0, rank).Select(i => (long)i).ToArray());
                    if (from != null && size != null) { Slice(In(0), from, from.Zip(size, (f, s) => s < 0 ? End : f + s).ToArray(), Enumerable.Range(0, rank).Select(i => (long)i).ToArray(), null, Out()); break; }
                    int type = InType(1); string end = Do("Add", new[] { In(1), In(2) }), toEnd = Do("Less", new[] { In(2), Number(0, InType(2)) });
                    Do("Slice", new[] { In(0), In(1), Do("Where", new[] { toEnd, Number(End, type), end }), axes }, Out()); break;
                }
            case 69: Do("Tile", new[] { In(0), In(1) }, Out()); break;
            case 130: Do("Expand", new[] { In(0), In(1) }, Out()); break;
            case 94: Do("Expand", new[] { In(1), In(0) }, Out()); break;
            case 93: Do("Expand", new[] { Number(0, OutType()), Do("Shape", new[] { In(0) }) }, Out()); break;
            case 77: One("Shape"); break;
            case 110: Do("Size", new[] { Do("Shape", new[] { In(0) }) }, Out()); break;
            case 96: Do("Range", new[] { In(0), In(1), In(2) }, Out()); break;
            case 145: BroadcastArgs(); break;
            case 34 or 60 or 100:
                {
                    int rank = Dims(0).Length; var amounts = FewInts(1); string pads;       // [before, after] of each dimension; ONNX has all befores first
                    if (amounts == null) pads = Reshape(Turn(In(1), L(1, 0)), L(-1)); else if (amounts.Length != 2 * rank) throw new InvalidDataException($"TFLite: {amounts.Length} paddings for {rank} dimensions"); else pads = Ints(Enumerable.Range(0, 2 * rank).Select(i => amounts[i % rank * 2 + i / rank]).ToArray());
                    Do("Pad", _code == 60 ? new[] { In(0), pads, In(2) } : new[] { In(0), pads }, Out(), ("mode", _code != 100 ? "constant" : Small(0) == 0 ? "reflect" : "symmetric")); break;
                }
            case 105:
                {
                    var axes = Known(1, "axes"); Slice(In(0), Array.ConvertAll(axes, _ => -1L), Array.ConvertAll(axes, _ => (long)-End), axes, Array.ConvertAll(axes, _ => -1L), Out()); break;
                }
            case 112:
                {
                    int time = Int(0), batch = Int(1), rank = Dims(0).Length; string x = In(0), lengths = In(1);
                    if (time < 0 || batch < 0 || time >= rank || batch >= rank || time == batch) throw new InvalidDataException("TFLite: REVERSE_SEQUENCE without two axes");
                    if (time + batch == 1) { Do("ReverseSequence", new[] { x, lengths }, Out(), ("time_axis", time), ("batch_axis", batch)); break; }
                    var order = new[] { batch, time }.Concat(Enumerable.Range(0, rank).Where(d => d != batch && d != time)).ToArray();
                    Turn(Do("ReverseSequence", new[] { Turn(x, L(order)), lengths }, null, ("time_axis", 1L), ("batch_axis", 0L)), Enumerable.Range(0, rank).Select(d => (long)Array.IndexOf(order, d)).ToArray(), Out()); break;
                }
            case 203: { int[] x = Dims(0); var by = Known(1, "dilations"); if (by.Length != x.Length || by.Any(b => b < 1)) throw new InvalidDataException("TFLite: DILATE with other dimensions"); Apart(In(0), x, by, In(2), Out()); break; }
            case 195: PadBetween(); break;
            case 198 or 205: ReduceWindow(); break;
            case 113 or 115: Diagonal(); break;

            // choosing, summing up, sorting
            case 36: Gather(In(0), In(1), Int(0), Dims(1)); break;
            case 107: Do("GatherND", new[] { In(0), In(1) }, Out()); break;
            case 122: Do("ScatterND", new[] { Do("Expand", new[] { Number(0, OutType()), In(2) }), In(0), In(1) }, Out(), ("reduction", "add")); break;
            case 68: SparseToDense(); break;
            case 125 or 153 or 154 or 155 or 157: Segments(); break;
            case 151: UpdateSlice(); break;
            case 201: GatherWindows(); break;
            case 190: ScatterWindows(); break;
            case 10: KeyLookup(); break;
            case 33: WeightedLookup(); break;
            case 85: OneHot(); break;
            case 40 or 74 or 81 or 82 or 89 or 91 or 140: Reduce(); break;
            case 56 or 79: Do(_code == 56 ? "ArgMax" : "ArgMin", new[] { In(0) }, Out(), ("axis", Known(1, "an axis")[0]), ("keepdims", 0L)); break;
            case 48: Add("TopK", new[] { In(0), Reshape(In(1), L(1)) }, new[] { Out(0), Out(1) }, ("axis", -1L)); break;
            case 109: Turn(Do("NonZero", new[] { In(0) }), L(1, 0), Out()); break;
            case 103: Add("Unique", new[] { In(0) }, new[] { Out(0), "", Out(1) }, ("sorted", 0L)); break;
            case 128: Do("CumSum", new[] { In(0), In(1) }, Out(), ("exclusive", Small(0)), ("reverse", Small(1))); break;
            case 120 or 121: NonMaxSuppression(); break;
            case 147: Bucketize(); break;
            case 146 or 148 or 149: Random(); break;

            // recurrent layers
            case 16 or 44 or 52: Lstm(); break;
            case 24 or 35 or 46: Rnn(); break;

            case 27: Svdf(); break;

            // other parts of the file, and values that stay
            case 31: Call(Int(0)); break;
            case 118: If(); break;
            case 119: While(); break;
            case 129: CallOnce(); break;
            case 142: VariableHandle(); break;
            case 143: ReadVariable(); break;
            case 144: AssignVariable(); break;
            case 209: Case(); break;
            case 206: Call(Int(1)); break;                  // STABLEHLO_COMPOSITE: an operator of another library, with what it does as a part of the file

            case 32: Custom(); break;
            default: throw No("this operator");
        }
    }

    private void One(string type, params (string, object)[] attributes) => Do(type, new[] { In(0) }, Out(), attributes);
    private string[] All() => Enumerable.Range(0, _op.Inputs.Length).Select(In).ToArray();

    private void FakeQuant()
    {
        double low = Real(0), high = Real(1); if (!(high > low)) throw No($"a range from {low} to {high}"); RoundedToRange(In(0), low, high, Math.Clamp(Int(2), 2, 16), Small(3) != 0, Out());
    }

    private void Convolution()
    {
        int[] x = Dims(0), w = Dims(1); bool deep = _code == 4; if (x.Length != 4 || w.Length != 4 || w[3] < 1 || (deep ? w[3] % x[3] : x[3] % w[3]) != 0) throw new InvalidDataException($"TFLite: weights [{string.Join(",", w)}] for [{string.Join(",", x)}]");
        var a = new List<(string, object)> { ("strides", L(Int(2, 1), Int(1, 1))), ("auto_pad", Small(0) == 0 ? "SAME_UPPER" : "VALID") };
        long[] dilations = deep ? L(Int(6, 1), Int(5, 1)) : L(Int(5, 1), Int(4, 1)); if (dilations[0] != 1 || dilations[1] != 1) a.Add(("dilations", dilations));
        long groups = deep ? x[3] : x[3] / w[3]; bool each = deep && w[3] == x[3];      // one filter a channel, [1, height, width, channels]: its kernels read the weights as they are
        if (each || !deep && groups == 1)
        {
            a.Add(("_data_format", "NHWC")); if (each && x[3] > 1) a.Add(("group", -1L));
            Do("Conv", Has(2) ? new[] { In(0), In(1), In(2) } : new[] { In(0), In(1) }, Into(deep ? 4 : 3), a.ToArray()); return;
        }
        // groups are slices of a picture only where the channels stand first
        if (groups != 1) a.Add(("group", groups)); string picture = Turn(In(0), L(0, 3, 1, 2)), weights = Turn(In(1), deep ? L(3, 0, 1, 2) : L(0, 3, 1, 2));
        Turn(Do("Conv", Has(2) ? new[] { picture, weights, In(2) } : new[] { picture, weights }, null, a.ToArray()), L(0, 2, 3, 1), Into(deep ? 4 : 3));
    }

    private void Convolution3D()
    {
        string y = Do("Conv", Has(2) ? new[] { Turn(In(0), L(0, 4, 1, 2, 3)), Turn(In(1), L(4, 3, 0, 1, 2)), In(2) } : new[] { Turn(In(0), L(0, 4, 1, 2, 3)), Turn(In(1), L(4, 3, 0, 1, 2)) }, null,
            ("strides", L(Int(1, 1), Int(3, 1), Int(2, 1))), ("dilations", L(Int(5, 1), Int(7, 1), Int(6, 1))), ("auto_pad", Small(0) == 0 ? "SAME_UPPER" : "VALID"));
        Turn(y, L(0, 2, 3, 4, 1), Into(4));
    }

    /// <summary>Of a picture, or of a volume: weights [size, channels out, channels in], the size of the result from the file.</summary>
    private void TransposedConvolution()
    {
        bool deep = _code == 141; int n = deep ? 3 : 2; int[] w = Dims(1), x = Dims(2), y = OutDims(); if (w.Length != n + 2 || x.Length != n + 2 || y.Length != n + 2) throw new InvalidDataException($"TFLite: a transposed convolution of [{string.Join(",", x)}]");
        long[] stride = deep ? L(Int(1, 1), Int(3, 1), Int(2, 1)) : L(Int(2, 1), Int(1, 1)), apart = deep ? L(Int(5, 1), Int(7, 1), Int(6, 1)) : L(1, 1), pads = new long[2 * n], more = new long[n];
        for (int d = 0; d < n; d++)
        {
            long full = (x[1 + d] - 1) * stride[d] + (w[d + (deep ? 0 : 1)] - 1) * apart[d] + 1, over = full - y[1 + d];      // what the output's size leaves of the full result
            if (over >= 0) { pads[d] = over / 2; pads[n + d] = over - over / 2; } else more[d] = -over;
        }
        long[] first = deep ? L(0, 4, 1, 2, 3) : L(0, 3, 1, 2), last = deep ? L(0, 2, 3, 4, 1) : L(0, 2, 3, 1);
        string[] inputs = { Turn(In(2), first), Turn(In(1), deep ? L(4, 3, 0, 1, 2) : L(3, 0, 1, 2)) }; if (Has(3)) inputs = inputs.Append(In(3)).ToArray();
        Turn(Do("ConvTranspose", inputs, null, ("strides", stride), ("pads", pads), ("dilations", apart), ("output_padding", more)), last, Into(deep ? 4 : 3));
    }

    /// <summary>SPACE_TO_BATCH_ND and back: blocks of the picture become pictures of their own, which is how files wrote dilated convolutions.</summary>
    private void Blocks(bool toBatch)
    {
        int[] x = Dims(0); var block = Known(1, "a block size"); var edges = Known(2, "paddings"); int m = block.Length, rank = x.Length; if (m < 1 || m >= rank || edges.Length != 2 * m || block.Any(b => b < 1)) throw new InvalidDataException("TFLite: blocks that do not fit"); long all = block.Aggregate(1L, (a, b) => a * b);
        long[] rest = x.Skip(1 + m).Select(d => (long)d).ToArray(); var ends = Enumerable.Range(2 * m + 1, rest.Length).Select(d => (long)d);
        if (toBatch)
        {
            string padded = In(0); var size = Enumerable.Range(0, m).Select(d => x[1 + d] + edges[2 * d] + edges[2 * d + 1]).ToArray();
            if (edges.Any(e => e != 0)) padded = Do("Pad", new[] { padded, Ints(Enumerable.Range(0, 2 * rank).Select(i => i % rank is var d && d >= 1 && d <= m ? edges[2 * (d - 1) + i / rank] : 0).ToArray()) });
            string cut = Reshape(padded, L(x[0]).Concat(Enumerable.Range(0, m).SelectMany(d => new[] { size[d] / block[d], block[d] })).Concat(rest).ToArray());
            Reshape(Turn(cut, Enumerable.Range(0, m).Select(d => 2L + 2 * d).Append(0).Concat(Enumerable.Range(0, m).Select(d => 1L + 2 * d)).Concat(ends).ToArray()), L(x[0] * all).Concat(Enumerable.Range(0, m).Select(d => size[d] / block[d])).Concat(rest).ToArray(), Out());
            return;
        }
        string parts = Reshape(In(0), block.Append(x[0] / all).Concat(x.Skip(1).Select(d => (long)d)).ToArray());
        string whole = Turn(parts, L(m).Concat(Enumerable.Range(0, m).SelectMany(d => new long[] { m + 1 + d, d })).Concat(ends).ToArray()); bool crops = edges.Any(e => e != 0);
        whole = Reshape(whole, L(x[0] / all).Concat(Enumerable.Range(0, m).Select(d => x[1 + d] * block[d])).Concat(rest).ToArray(), crops ? null : Out());
        if (crops) Slice(whole, Enumerable.Range(0, m).Select(d => edges[2 * d]).ToArray(), Enumerable.Range(0, m).Select(d => x[1 + d] * block[d] - edges[2 * d + 1]).ToArray(), Enumerable.Range(1, m).Select(d => (long)d).ToArray(), null, Out());
    }

    private void FullyConnected()
    {
        if (Small(1) != 0) throw No("the shuffled weight format"); int[] x = Dims(0), w = Dims(1); if (w.Length != 2 || x.Length == 0) throw new InvalidDataException($"TFLite: FULLY_CONNECTED with weights [{string.Join(",", w)}]");
        bool keep = Small(2) != 0 && x.Length != 2, flat = x.Length == 2 && x[1] == w[1]; string to = Into(0), a = flat ? In(0) : Reshape(In(0), L(-1, w[1]));
        string y = Do("Gemm", Has(2) ? new[] { a, In(1), In(2) } : new[] { a, In(1) }, keep ? null : to, ("transB", 1L));
        if (keep) Reshape(y, x.Take(x.Length - 1).Select(d => (long)d).Append(w[0]).ToArray(), to);
    }

    private void StridedSlice()
    {
        int rank = Dims(0).Length, startAll = Int(0), endAll = Int(1), ellipsis = Int(2), added = Int(3), dropped = Int(4); var steps = Known(3, "steps"); var from = FewInts(1); var to = FewInts(2); int n = steps.Length;
        long[] starts = new long[n], ends = new long[n], axes = new long[n]; var drop = new List<long>(); var insert = new List<long>(); int used = 0, axis = 0, place = 0;
        for (int i = 0; i < n; i++)
        {
            if ((ellipsis >> i & 1) != 0) { int skip = rank - Enumerable.Range(0, n).Count(k => k != i && (added >> k & 1) == 0); if (skip < 0) throw new InvalidDataException("TFLite: STRIDED_SLICE of more dimensions than there are"); axis += skip; place += skip; continue; }
            if ((added >> i & 1) != 0) { insert.Add(place++); continue; }
            if (axis >= rank) throw new InvalidDataException("TFLite: STRIDED_SLICE of more dimensions than there are");
            axes[used] = axis; bool one = (dropped >> i & 1) != 0; steps[used] = one ? 1 : steps[i]; if (one) drop.Add(axis); else place++; axis++;
            if (from != null && to != null)
            {
                starts[used] = one || (startAll >> i & 1) == 0 ? from[i] : steps[used] > 0 ? 0 : End;
                ends[used] = one ? from[i] == -1 ? End : from[i] + 1 : (endAll >> i & 1) != 0 ? steps[used] > 0 ? End : -End : to[i] + (Small(5) != 0 ? from[i] : 0);
            }
            used++;
        }
        Array.Resize(ref starts, used); Array.Resize(ref ends, used); Array.Resize(ref axes, used); Array.Resize(ref steps, used);
        bool reshape = drop.Count + insert.Count > 0; string? output = reshape ? null : Out(); string x;
        if (from != null && to != null) x = used == 0 ? Do("Identity", new[] { In(0) }, output) : Slice(In(0), starts, ends, axes, steps, output);
        else
        {
            if (ellipsis != 0 || added != 0 || Small(5) != 0) throw No("a range that only the run knows, with new or left out dimensions,");
            int type = InType(1); string Mask(Func<int, bool> bit) => Constant(new[] { n }, Enumerable.Range(0, n).Select(i => bit(i) ? 1f : 0f).ToArray(), OnnxDataType.BOOL); string Each(Func<int, long> value) => Constant(new[] { n }, Enumerable.Range(0, n).Select(i => (float)value(i)).ToArray(), type); bool One(int i) => (dropped >> i & 1) != 0;
            string begin = Do("Where", new[] { Mask(i => !One(i) && (startAll >> i & 1) != 0), Each(i => steps[i] > 0 ? 0 : End), In(1) }), next = Do("Where", new[] { Do("Equal", new[] { In(1), Number(-1, type) }), Number(End, type), Do("Add", new[] { In(1), Number(1, type) }) });
            string end = Do("Where", new[] { Mask(One), next, Do("Where", new[] { Mask(i => (endAll >> i & 1) != 0), Each(i => steps[i] > 0 ? End : -End), In(2) }) });
            x = Do("Slice", new[] { In(0), begin, end, Ints(axes), Ints(steps) }, output);
        }
        if (drop.Count > 0) x = Do("Squeeze", new[] { x, Ints(drop.ToArray()) }, insert.Count > 0 ? null : Out());
        if (insert.Count > 0) Do("Unsqueeze", new[] { x, Ints(insert.ToArray()) }, Out());
    }

    private void Gather(string x, string at, int axis, int[] places)
    {
        int[] data = Dims(_code == 7 ? 1 : 0); axis = Axis(axis, data.Length); int batch = _code == 36 ? Int(1) : 0; if (batch < 0) batch += places.Length;
        if (batch == 0)
        {
            if (places.Aggregate(1L, (a, b) => a * b) != 1) { Do("Gather", new[] { x, at }, Out(), ("axis", axis)); return; }
            // one place: whether its dimension stays depends on how the place is written, which its value does not show
            Reshape(Do("Gather", new[] { x, at }, null, ("axis", axis)), data.Take(axis).Concat(places).Concat(data.Skip(axis + 1)).Select(d => (long)d).ToArray(), Out()); return;
        }
        if (batch > axis || batch > places.Length) throw new InvalidDataException("TFLite: GATHER with more batch dimensions than there are");
        int rank = data.Length; if (axis > batch) x = Turn(x, Enumerable.Range(0, batch).Append(axis).Concat(Enumerable.Range(batch, rank - batch).Where(d => d != axis)).Select(d => (long)d).ToArray());
        string picked = Do("GatherND", new[] { x, Do("Unsqueeze", new[] { at, Ints(-1) }) }, axis > batch ? null : Out(), ("batch_dims", batch)); if (axis == batch) return;
        int between = axis - batch, chosen = places.Length - batch, total = rank - 1 + chosen;       // batch, places, the dimensions before the axis, those behind it -> batch, before, places, behind
        Turn(picked, Enumerable.Range(0, batch).Concat(Enumerable.Range(batch + chosen, between)).Concat(Enumerable.Range(batch, chosen)).Concat(Enumerable.Range(batch + chosen + between, total - batch - chosen - between)).Select(d => (long)d).ToArray(), Out());
    }

    private void Reduce()
    {
        string type = _code switch { 40 => "ReduceMean", 74 => "ReduceSum", 81 => "ReduceProd", 82 or 91 => "ReduceMax", 89 or 140 => "ReduceMin", _ => "" }; long keep = Small(0) != 0 ? 1 : 0; var axes = FewInts(1);
        if (_code == 40 && Whole(InType(0)))       // whole numbers: the sum, divided and rounded to zero
        {
            long count = (axes ?? throw No("axes that only the run knows")).Select(a => Axis(a, Dims(0).Length)).Distinct().Aggregate(1L, (n, a) => n * Dims(0)[a]);
            Do("Div", new[] { Do("ReduceSum", new[] { In(0), Ints(axes) }, null, ("keepdims", keep), ("noop_with_empty_axes", 1L)), Number(count, InType(0)) }, Out()); return;
        }
        Do(type, new[] { In(0), axes != null ? Ints(axes) : In(1) }, Out(), ("keepdims", keep), ("noop_with_empty_axes", 1L));
    }

    /// <summary>A place outside the range has the off value everywhere: ONNX's OneHot counts negative ones from the end.</summary>
    private void OneHot()
    {
        int rank = Dims(0).Length, axis = Int(0) < 0 ? rank : Int(0); if (axis > rank) throw new InvalidDataException($"TFLite: ONE_HOT along axis {axis} of {rank} dimensions"); int type = InType(0);
        string all = Reshape(Do("Range", new[] { Number(0, OnnxDataType.INT32), In(1), Number(1, OnnxDataType.INT32) }), L(-1).Concat(Enumerable.Repeat(1L, rank - axis)).ToArray());
        Do("Where", new[] { Do("Equal", new[] { Do("Unsqueeze", new[] { In(0), Ints(axis) }), type == OnnxDataType.INT32 ? all : Do("Cast", new[] { all }, null, ("to", type)) }), In(2), In(3) }, Out());
    }

    private void SparseToDense()
    {
        int[] at = Dims(0), values = Dims(2); int n = at.Length == 0 ? 1 : at[0], type = OutType();
        string places = at.Length == 2 ? In(0) : Reshape(In(0), L(n, 1)), what = values.Length > 0 && values[0] == n ? In(2) : Do("Expand", new[] { In(2), Ints(n) });
        Do("ScatterND", new[] { Do("Expand", new[] { Has(3) ? In(3) : Number(0, type), In(1) }), places, what }, Out());
    }

    /// <summary>SEGMENT_SUM and the UNSORTED_SEGMENT ones: rows with the same number are taken together. A row with a negative number is left out.</summary>
    private void Segments()
    {
        int[] x = Dims(0), ids = Dims(1), y = OutDims(); int type = OutType(); long rows = _code == 125 ? y.Length > 0 && y[0] > 0 ? y[0] : (long)(Few(1)?.Max() ?? throw No("a number of segments that only the run knows")) + 1 : Known(2, "a number of segments")[0]; var rest = x.Skip(ids.Length).Select(d => (long)d).ToArray();
        double start = _code switch { 153 => 1, 154 => Whole(type) ? int.MinValue : float.MinValue, 157 => Whole(type) ? int.MaxValue : float.MaxValue, _ => 0 }; string at = In(1);
        if (_code != 125) at = Do("Where", new[] { Do("Less", new[] { at, Number(0, InType(1)) }), Number(rows, InType(1)), at });       // into a row behind the last, which is cut off again
        string table = Do("Expand", new[] { Number(start, type), Ints(L(_code == 125 ? rows : rows + 1).Concat(rest).ToArray()) });
        string all = Do("ScatterND", new[] { table, Do("Unsqueeze", new[] { at, Ints(-1) }), In(0) }, _code == 125 ? Out() : null, ("reduction", _code switch { 153 => "mul", 154 => "max", 157 => "min", _ => "add" }));
        if (_code != 125) Slice(all, L(0), L(rows), L(0), null, Out());
    }

    /// <summary>A block of new values into a larger tensor, at a place the run may know first; it is moved back until the block fits.</summary>
    private void UpdateSlice()
    {
        int[] x = Dims(0), u = Dims(1); int rank = x.Length, split = 0; if (u.Length != rank) throw new InvalidDataException("TFLite: DYNAMIC_UPDATE_SLICE with another number of dimensions"); for (int d = 0; d < rank; d++) { if (u[d] > x[d]) throw new InvalidDataException("TFLite: DYNAMIC_UPDATE_SLICE with a larger block"); if (u[d] != x[d]) split = d + 1; }
        if (split == 0) { Do("Identity", new[] { In(1) }, Out()); return; }
        long count = 1; for (int d = 0; d < split; d++) count *= u[d]; if (count > 1 << 20) throw No($"a block of {count} separate pieces");
        var places = new float[count * split]; for (long i = 0; i < count; i++) { long rest = i; for (int d = split - 1; d >= 0; d--) { places[i * split + d] = rest % u[d]; rest /= u[d]; } }
        int type = InType(2); string start = Do("Min", new[] { Do("Max", new[] { split == rank ? In(2) : Slice(In(2), L(0), L(split), L(0)), Number(0, type) }), Constant(new[] { split }, Enumerable.Range(0, split).Select(d => (float)(x[d] - u[d])).ToArray(), type) });
        Do("ScatterND", new[] { In(0), Do("Add", new[] { Constant(new[] { (int)count, split }, places, type), start }), Reshape(In(1), L(count).Concat(u.Skip(split).Select(d => (long)d)).ToArray()) }, Out());
    }

    private void Diagonal()
    {
        int[] x = Dims(0); int type = OutType(), rank = x.Length; if (rank < (_code == 113 ? 1 : 2)) throw new InvalidDataException("TFLite: a diagonal without a matrix"); long columns = x[rank - 1], rows = _code == 113 ? columns : x[rank - 2];
        string Count(long n, long[] shape) => Reshape(Do("Range", new[] { Number(0, OnnxDataType.INT32), Number(n, OnnxDataType.INT32), Number(1, OnnxDataType.INT32) }), shape);
        string on = Do("Equal", new[] { Count(rows, L(rows, 1)), Count(columns, L(1, columns)) });
        if (_code == 113) { Do("Where", new[] { on, Do("Unsqueeze", new[] { In(0), Ints(-2) }), Number(0, type) }, Out()); return; }
        string diagonal = In(1); long n = Math.Min(rows, columns); if (n < columns) diagonal = Do("Pad", new[] { diagonal, Ints(new long[2 * (rank - 1) - 1].Append(columns - n).ToArray()) });
        Do("Where", new[] { on, Do("Unsqueeze", new[] { diagonal, Ints(-2) }), In(0) }, Out());
    }

    private void BroadcastArgs()
    {
        int a = Dims(0)[0], b = Dims(1)[0], n = Math.Max(a, b), type = InType(0); string Long(int k, int have) => have == n ? In(k) : Do("Concat", new[] { Constant(new[] { n - have }, Enumerable.Repeat(1f, n - have).ToArray(), type), In(k) }, null, ("axis", 0L));
        string left = Long(0, a), right = Long(1, b); Do("Where", new[] { Do("Equal", new[] { left, Number(1, type) }), right, left }, Out());
    }

    private void NonMaxSuppression()
    {
        float sigma = _code == 120 || !Has(5) ? 0 : (Few(5) ?? throw No("a soft_nms_sigma that only the run knows")) is { Length: 1 } s ? s[0] : 0; long most = Known(2, "a number of boxes")[0]; int type = OutType(); string scores = Temporary(), chosen = Temporary();
        // with a sigma the scores of boxes that overlap a chosen one go down; the second output has what became of them. Without one this is still TensorFlow's rule: an overlap that only reaches the limit is too much
        Add("NonMaxSuppression", new[] { Do("Unsqueeze", new[] { In(0), Ints(0) }), Reshape(In(1), L(1, 1, -1)), Reshape(In(2), L(1)), Reshape(In(3), L(1)), Reshape(In(4), L(1)) }, new[] { chosen, scores }, ("soft_nms_sigma", sigma));
        string boxes = Reshape(Slice(chosen, L(2), L(3), L(1)), L(-1));
        void Filled(string values, int of, string output) => Slice(Do("Concat", new[] { values, Do("Expand", new[] { Number(0, of), Ints(most) }) }, null, ("axis", 0L)), L(0), L(most), L(0), null, output);       // zeros behind the last box
        Filled(boxes, type, Out(0)); if (_code == 121) Filled(scores, OnnxDataType.FLOAT, Out(1));
        Do("Size", new[] { boxes }, Out(_code == 121 ? 2 : 1));
    }

    private void Bucketize()
    {
        int at = _options == 0 ? 0 : _file.ReadFieldOffset(_options, 0), n = at == 0 ? 0 : _file.VectorLength(at); Spend(8L * n); var limits = new float[n]; for (int i = 0; i < n; i++) limits[i] = _file.ReadFloat32(_file.VectorScalarOffset(at, i, 4));
        if (n == 0) { Do("Expand", new[] { Number(0, OutType()), Do("Shape", new[] { In(0) }) }, Out()); return; }
        string passed = Do("GreaterOrEqual", new[] { Do("Unsqueeze", new[] { Whole(InType(0)) ? Do("Cast", new[] { In(0) }, null, ("to", OnnxDataType.FLOAT)) : In(0), Ints(-1) }), Constant(new[] { n }, limits) });
        Do("ReduceSum", new[] { Do("Cast", new[] { passed }, null, ("to", OutType())), Ints(-1) }, Out(), ("keepdims", 0L));
    }

    private void Random()
    {
        var seed = new List<(string, object)>(); if (Int(0) != 0 || Int(1) != 0) seed.Add(("seed", (double)(Int(0) * 31L + Int(1))));     // the low halves of two 64-bit numbers
        if (_code == 149) { Do("Multinomial", new[] { In(0) }, Out(), seed.Append(("sample_size", Known(1, "a number of samples")[0])).Append(("dtype", OutType())).ToArray()); return; }
        Do(_code == 146 ? "RandomNormal" : "RandomUniform", Array.Empty<string>(), Out(), seed.Append(("shape", Known(0, "a shape"))).ToArray());
    }

    /// <summary>One step a run, or a sequence with the batch or the time first; both directions as two layers, whose results may be put together.</summary>
    private void Layers(int hidden, bool oneStep, bool timeFirst, bool bothWays, bool merged, Action<string, bool, string> layer)
    {
        string x = oneStep ? Do("Unsqueeze", new[] { In(0), Ints(0) }) : timeFirst ? In(0) : Turn(In(0), L(1, 0, 2));
        string Way(bool back, string? to)      // [time, 1, batch, hidden] -> [batch, hidden], [time, batch, hidden] or [batch, time, hidden]
        {
            string y = Temporary(); layer(x, back, y);
            return oneStep ? Reshape(y, L(-1, hidden), to) : timeFirst ? Do("Squeeze", new[] { y, Ints(1) }, to) : Turn(Do("Squeeze", new[] { y, Ints(1) }), L(1, 0, 2), to);
        }
        if (!bothWays) { Way(false, Out()); return; }
        if (merged) { Do("Concat", new[] { Way(false, null), Way(true, null) }, Out(), ("axis", -1L)); return; }
        Way(false, Out(0)); Way(true, Out(1));
    }

    private string Function(int code) => code switch { 0 => "Affine", 1 => "Relu", 4 => "Tanh", _ => throw No($"the activation {code} in a recurrent layer") };      // Affine is x itself, as its numbers are 1 and 0

    private void Rnn()
    {
        bool both = _code == 46, one = _code == 24; if (both && Has(9)) throw No("an input of its own for the second layer"); string function = Function(Small(one ? 0 : 1));
        if (Dims(1).Length != 2) throw new InvalidDataException("TFLite: a recurrent layer without weights"); int hidden = Dims(1)[0], width = Dims(1)[1];
        Layers(hidden, one, !one && Small(0) != 0, both, both && Small(2) != 0, (x, back, y) =>
        {
            int k = back ? 5 : 1; string last = Stays(k + 3) ? Temporary() : "", b = Do("Concat", new[] { In(k + 2), Constant(new[] { hidden }, new float[hidden]) }, null, ("axis", 0L));
            Add("RNN", new[] { x, Reshape(In(k), L(1, hidden, width)), Reshape(In(k + 1), L(1, hidden, hidden)), Reshape(b, L(1, 2 * hidden)), "", State(k + 3, hidden) }, new[] { y, last }, ("hidden_size", hidden), ("activations", new[] { function }), ("direction", back ? "reverse" : "forward")); Keep(k + 3, last);
        });
    }

    /// <summary>TensorFlow Lite has the gates input, forget, cell, output, each with matrices of its own; ONNX has them in one, as input, output, forget, cell.</summary>
    private void Lstm()
    {
        bool both = _code == 52, one = _code == 16; int function = Small(0); float cell = Real(1);
        if (one && Small(3) != 0) throw No("the basic kernel of the first version"); if (!both && _op.Inputs.Length > 20 && Enumerable.Range(20, _op.Inputs.Length - 20).Any(Has)) throw No("layer normalization"); if (both && Enumerable.Range(39, Math.Max(0, _op.Inputs.Length - 39)).Any(Has)) throw No("an input of its own for the second layer");
        if (Has(16) || both && Has(33)) throw No("a projection of the output"); if (!both && !one && Small(5) != 0) throw No("diagonal recurrent weights");
        if (Dims(2).Length != 2) throw new InvalidDataException("TFLite: a recurrent layer without weights"); int hidden = Dims(2)[0], width = Dims(2)[1];
        Layers(hidden, one, !one && (both ? Small(4, 1) : Small(3)) != 0, both, both && Small(3) != 0, (x, back, y) =>
        {
            int k = back ? 17 : 0; bool coupled = !Has(k + 1);       // no input gate: it lets in what the forget gate leaves, 1 - s(z) = s(-z)
            string Gates(int first, long inner, bool matrices)
            {
                string forget = In(first + 1), input = coupled ? Do("Neg", new[] { forget }) : In(first); var parts = new[] { input, In(first + 3), forget, In(first + 2) };
                return matrices ? Reshape(Do("Concat", parts, null, ("axis", 0L)), L(1, 4 * hidden, inner)) : Reshape(Do("Concat", parts.Append(Constant(new[] { 4 * hidden }, new float[4 * hidden])).ToArray(), null, ("axis", 0L)), L(1, 8 * hidden));
            }
            string peep = "";
            if (Has(k + 10)) { string forget = In(k + 10); peep = Reshape(Do("Concat", new[] { coupled ? Do("Neg", new[] { forget }) : In(k + 9), In(k + 11), forget }, null, ("axis", 0L)), L(1, 3 * hidden)); }
            int state = !both ? 18 : back ? 37 : 35; string h = State(state, hidden), c = State(state + 1, hidden); if (h == "" != (c == "")) throw No("a state for one of hidden and cell"); string lastHidden = Stays(state) ? Temporary() : "", lastCell = Stays(state + 1) ? Temporary() : "";
            var a = new List<(string, object)> { ("hidden_size", hidden), ("activations", new[] { "Sigmoid", Function(function), Function(function) }), ("direction", back ? "reverse" : "forward") }; if (cell > 0) a.Add(("cell_clip", cell));
            Add("LSTM", new[] { x, Gates(k + 1, width, true), Gates(k + 5, hidden, true), Gates(k + 12, 0, false), "", h, c, peep }, new[] { y, lastHidden, lastCell }, a.ToArray()); Keep(state, lastHidden); Keep(state + 1, lastCell);
        });
    }
}
