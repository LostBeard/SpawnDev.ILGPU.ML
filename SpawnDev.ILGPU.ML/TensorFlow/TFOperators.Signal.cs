using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Onnx;

namespace SpawnDev.ILGPU.ML.TensorFlow;

// Complex numbers and Fourier transforms, and the recurrent layers that TensorFlow has as one node.
internal sealed partial class TFOperators
{
    // ── Complex numbers: the graph has them as real numbers with one more dimension at the end, the real and the imaginary part ──

    private const int Complex64 = 8, Complex128 = 18;
    private static bool IsComplex(int type) => type is Complex64 or Complex128;
    private bool Paired(int k) => k < _in.Length && IsComplex(_common.Values[_in[k]].Type);

    /// <summary>In the name of what the node writes while it is translated for one of the two parts.</summary>
    private string _half = "";

    private string OutPair(int[]? shape, int output = 0) { string name = Named(output); _common.Values[name] = (Complex64, shape); _graph.InitializerDataTypes![name] = OnnxDataType.FLOAT; Give(output, name); return name; }

    /// <summary>The real (0) or the imaginary (1) parts.</summary>
    private string PartOf(string pairs, int part, string? output = null) => Do("Squeeze", new[] { Slice(pairs, L(part), L(part + 1), L(-1)), Ints(-1) }, output);

    private string Join(string real, string imaginary, bool alike, string? output = null)
    {
        if (!alike) (real, imaginary) = (Do("Expand", new[] { real, Do("Shape", new[] { imaginary }) }), Do("Expand", new[] { imaginary, Do("Shape", new[] { real }) }));
        return Do("Concat", new[] { Do("Unsqueeze", new[] { real, Ints(-1) }), Do("Unsqueeze", new[] { imaginary, Ints(-1) }) }, output, ("axis", -1L));
    }

    /// <summary>The same with the sign of the imaginary parts turned.</summary>
    private string Mirrored(string pairs, string? output = null) => Do("Mul", new[] { pairs, Constant(new[] { 2 }, new[] { 1f, -1f }) }, output);

    private string Product(string a, string b, string? output)
    {
        string ar = PartOf(a, 0), ai = PartOf(a, 1), br = PartOf(b, 0), bi = PartOf(b, 1); string Times(string x, string y) => Do("Mul", new[] { x, y });
        return Join(Do("Sub", new[] { Times(ar, br), Times(ai, bi) }), Do("Add", new[] { Times(ar, bi), Times(ai, br) }), true, output);
    }

    /// <summary>Nodes with complex numbers. False: the node has none, or there is nothing special about it; one that cannot take them is refused where it reads its input.</summary>
    private bool Complexes()
    {
        string op = _node.Op;
        if (op is "FFT" or "FFT2D" or "FFT3D" or "IFFT" or "IFFT2D" or "IFFT3D" or "RFFT" or "RFFT2D" or "RFFT3D" or "IRFFT" or "IRFFT2D" or "IRFFT3D") { Transform(op[0] == 'I', op.Contains("RFFT"), op.EndsWith("2D") ? 2 : op.EndsWith("3D") ? 3 : 1); return true; }
        if (op == "Complex") { Join(In(0), In(1), Sides(0) is { } p && Sides(1) is { } q && p.SequenceEqual(q) && p.All(d => d >= 0), OutPair(Wide(0, 1))); return true; }
        if (op == "Cast" && !Paired(0) && IsComplex(_node.GetAttrType("DstT"))) { Join(Cast(In(0), OnnxDataType.FLOAT), Number(0), false, OutPair(Sides(0))); return true; }
        if (!Paired(0) && !Paired(1)) return false;
        switch (op)
        {
            case "Abs" or "ComplexAbs": Do("ReduceL2", new[] { Value(0), Ints(-1) }, Out(Sides(0), Float), ("keepdims", 0L)); return true;
            case "Real": PartOf(Value(0), 0, Out(Sides(0), Float)); return true;
            case "Imag": PartOf(Value(0), 1, Out(Sides(0), Float)); return true;
            case "Angle": Atan2(PartOf(Value(0), 1), PartOf(Value(0), 0), Out(Sides(0), Float)); return true;
            case "Shape": { int to = _node.GetAttrType("out_type", Int32); string all = Do("Shape", new[] { Value(0) }, null, ("end", -1L)); Cast(all, OnnxOf(to), Out(new[] { Sides(0)?.Length ?? -1 }, to)); return true; }
            case "Exp":
                {
                    string turn = PartOf(Value(0), 1), far = Do("Exp", new[] { PartOf(Value(0), 0) }); Join(Do("Mul", new[] { far, Do("Cos", new[] { turn }) }), Do("Mul", new[] { far, Do("Sin", new[] { turn }) }), true, OutPair(Sides(0))); return true;
                }
            case "Conj": Mirrored(Value(0), OutPair(Sides(0))); return true;
            case "Neg": Do("Neg", new[] { Value(0) }, OutPair(Sides(0))); return true;
            case "Square": Product(Value(0), Value(0), OutPair(Sides(0))); return true;
            case "Cast": { int to = _node.GetAttrType("DstT"); if (IsComplex(to)) Same(); else Cast(PartOf(Value(0), 0), OnnxOf(to), Out(Sides(0), to)); return true; }
            case "Add" or "AddV2" or "Sub" when Paired(0) && Paired(1): Do(op == "Sub" ? "Sub" : "Add", new[] { Value(0), Value(1) }, OutPair(Wide(0, 1))); return true;
            case "Mul" when Paired(0) && Paired(1): Product(Value(0), Value(1), OutPair(Wide(0, 1))); return true;
            case "RealDiv" or "Div" when Paired(0) && Paired(1): Do("Div", new[] { Product(Value(0), Mirrored(Value(1)), null), Do("ReduceSumSquare", new[] { Value(1), Ints(-1) }, null, ("keepdims", 1L)) }, OutPair(Wide(0, 1))); return true;

            // what only moves or adds up values does so with both parts
            case "Reshape" or "ExpandDims" or "Squeeze" or "Transpose" or "Concat" or "ConcatV2" or "Pack" or "Unpack" or "Split" or "SplitV" or "Slice" or "StridedSlice" or "Gather" or "GatherV2" or "GatherNd" or "Tile" or "Pad" or "PadV2" or "MirrorPad" or "BroadcastTo"
                or "ReverseV2" or "Roll" or "Sum" or "Mean" or "AddN" or "Select" or "SelectV2" or "ZerosLike":
                {
                    var all = _in; var made = new string?[2][];
                    for (int part = 0; part < 2; part++)
                    {
                        _in = all.Select(value => { var (type, shape) = _common.Values[value]; if (!IsComplex(type)) return value; string half = PartOf(value, part); Note(half, Float, shape); return half; }).ToArray();
                        _half = part == 0 ? "/real" : "/imaginary"; _scope.Done[_node.Name] = Array.Empty<string?>(); Translate(); made[part] = _scope.Done[_node.Name];
                    }
                    _half = ""; _in = all; _scope.Done[_node.Name] = Array.Empty<string?>();
                    for (int k = 0; k < made[0].Length; k++) if (made[0][k] is { } real && made[1][k] is { } imaginary) Join(real, imaginary, true, OutPair(_common.Values[real].Shape, k));
                    return true;
                }
        }
        return false;
    }

    /// <param name="real">From real numbers to the half of the spectrum that says it all, or back from it.</param>
    /// <param name="over">How many of the last dimensions.</param>
    private void Transform(bool inverse, bool real, int over)
    {
        int rank = Rank(0), first = rank - over; if (first < 0) throw Wrong($"has an input of {rank} dimensions"); var shape = Sides(0)!; var length = real ? Few(1, "a length") : null;
        if (length != null && (length.Length != over || length.Any(n => n < 1 || n > int.MaxValue))) throw Wrong($"has the lengths [{string.Join(",", length)}]");
        string Along(string x, int d, bool cut, bool half = false, string? to = null) => Do("DFT", new[] { x, cut ? Number(length![d], OnnxDataType.INT64) : "", Number(first + d, OnnxDataType.INT64) }, to, ("inverse", inverse ? 1L : 0L), ("onesided", half ? 1L : 0L));
        if (length == null) { string y = Value(0); for (int d = over - 1; d >= 0; d--) y = Along(y, d, false, false, d == 0 ? OutPair(shape) : null); return; }
        var (n, held) = (length[^1], length[^1] / 2 + 1); var end = shape[..first].Concat(length.Select(v => (int)v)).ToArray();
        if (!inverse)
        {
            end[^1] = (int)held; string y = Along(Do("Unsqueeze", new[] { Real(0), Ints(-1) }), over - 1, true, true, over == 1 ? OutPair(end) : null); for (int d = over - 2; d >= 0; d--) y = Along(y, d, true, false, d == 0 ? OutPair(end) : null); return;
        }
        // back: the other half is the mirror image of this one, with the signs of the imaginary parts turned
        string x = Value(0); for (int d = 0; d < over - 1; d++) x = Along(x, d, true);
        if (shape[^1] != held) { var pads = new long[2 * rank + 2]; pads[^2] = held; x = Slice(Do("Pad", new[] { x, Ints(pads) }), L(0), L(held), L(rank - 1)); }
        if (n > held) x = Do("Concat", new[] { x, Mirrored(Slice(x, L(n - held), L(0), L(rank - 1), L(-1))) }, null, ("axis", rank - 1L));
        PartOf(Along(x, over - 1, false), 0, Out(end, Float));
    }

    // ── Recurrent layers as one node ──

    /// <summary>One step of an LSTM: its input, the cell, the forget and the output gate, the new content, tanh of the cell, the state.</summary>
    /// <param name="w">The place of the weights among the inputs; behind them the three peepholes and the bias.</param>
    private string[] Step(string x, string cell, string state, int w)
    {
        bool second = _node.Op.EndsWith("V2"), looks = Flag("use_peephole"); double forget = second ? 0 : Real("forget_bias", 1), limit = Real("cell_clip", _node.Op == "LSTMBlockCell" ? 3 : _node.Op == "BlockLSTM" ? 3 : 0); string Add(string a, string b) => Do("Add", new[] { a, b }); string Times(string a, string b) => Do("Mul", new[] { a, b });
        var gate = Enumerable.Range(0, 4).Select(_ => Temporary()).ToArray(); this.Add("Split", new[] { Add(Do("MatMul", new[] { Do("Concat", new[] { x, state }, null, ("axis", 1L)), In(w) }), In(w + 4)) }, gate, ("axis", 1L), ("num_outputs", 4L)); string Gate(string sum, int peephole, string seen) => Do("Sigmoid", new[] { looks ? Add(sum, Times(seen, In(w + peephole))) : sum });
        string take = Gate(gate[0], 1, cell), made = Do("Tanh", new[] { gate[second ? 2 : 1] }), keep = gate[second ? 1 : 2]; keep = Gate(forget != 0 ? Add(keep, Number(forget)) : keep, 2, cell); string next = Add(Times(take, made), Times(keep, cell));
        if (limit > 0) next = Do("Clip", new[] { next }, null, ("min", -limit), ("max", limit)); string give = Gate(gate[3], 3, next), seen = Do("Tanh", new[] { next }); return new[] { take, next, keep, give, made, seen, Times(give, seen) };
    }

    private void LstmCell() { var y = Step(In(0), In(1), In(2), 3); var shape = Sides(1); for (int k = 0; k < y.Length; k++) if (Wanted(k)) Do("Identity", new[] { y[k] }, Out(shape, Float, k)); }

    /// <summary>All steps. What the gates did in each of them can be read too; most graphs read only the states, and then this is ONNX's LSTM.</summary>
    private void BlockLstm()
    {
        const int w = 4; var x = Sides(1); if (Sides(w) is not { Length: 2 } size || size[1] < 4 || size[1] % 4 != 0) throw No("weights of an unknown size"); int hidden = size[1] / 4, inputs = size[0] - hidden; int[] shape = { x?[0] ?? -1, x?[1] ?? Sides(2)?[0] ?? -1, hidden };
        bool second = _node.Op.EndsWith("V2"), looks = Flag("use_peephole"), all = Fixed(0) is { Length: 1 } steps && steps[0] == shape[0]; var wanted = Enumerable.Range(0, 7).Where(Wanted).ToArray();
        if (wanted is [6] && Fixed(w) is { } weights && Fixed(w + 4) is { } bias && (!looks || Enumerable.Range(w + 1, 3).All(k => Fixed(k) != null)))
        {
            int[] gate = { 0, 3, second ? 1 : 2, second ? 2 : 1 };       // ONNX's order: input, output, forget, cell
            float[] Rows(int from, int count) { var y = new float[4 * hidden * count]; for (int g = 0, i = 0; g < 4; g++) for (int h = 0; h < hidden; h++) for (int r = 0; r < count; r++) y[i++] = weights[(from + r) * 4 * hidden + gate[g] * hidden + h]; return y; }
            float forget = second ? 0 : (float)Real("forget_bias", 1); double limit = Real("cell_clip", second ? 0 : 3); var b = new float[8 * hidden]; for (int g = 0; g < 4; g++) for (int h = 0; h < hidden; h++) b[g * hidden + h] = bias[gate[g] * hidden + h] + (g == 2 ? forget : 0);
            string lengths = all ? "" : Do("Expand", new[] { Reshape(Cast(In(0), OnnxDataType.INT32), L(1)), Do("Shape", new[] { In(1) }, null, ("start", 1L), ("end", 2L)) }); string First(int k) => Do("Unsqueeze", new[] { In(k), Ints(0) });
            var given = new List<string> { In(1), Constant(new[] { 1, 4 * hidden, inputs }, Rows(0, inputs)), Constant(new[] { 1, 4 * hidden, hidden }, Rows(inputs, hidden)), Constant(new[] { 1, 8 * hidden }, b), lengths, First(3), First(2) };
            if (looks) given.Add(Constant(new[] { 1, 3 * hidden }, Fixed(w + 1)!.Concat(Fixed(w + 3)!).Concat(Fixed(w + 2)!).ToArray())); var options = new List<(string, object)> { ("hidden_size", (long)hidden) }; if (limit > 0) options.Add(("cell_clip", limit));
            Do("Squeeze", new[] { Do("LSTM", given.ToArray(), null, options.ToArray()), Ints(1) }, Out(shape, Float, 6)); return;
        }
        string name = Named(0) + "/body"; var inner = Inner("body"); string cell = name + "/cell", state = name + "/state"; int[] one = shape[1..]; inner.Note(cell, Float, one); inner.Note(state, Float, one); inner.Note(name + "/step", Int64, Array.Empty<int>());
        var y = inner.Step(inner.Do("Gather", new[] { In(1), name + "/step" }, null, ("axis", 0L)), cell, state, w); (string, int, int[]?) Of(string value) => (value, OnnxDataType.FLOAT, one);
        var body = Body(name, inner, new[] { (name + "/step", OnnxDataType.INT64, Array.Empty<int>()), (name + "/go", OnnxDataType.BOOL, Array.Empty<int>()), Of(cell), Of(state) }!, new[] { (name + "/go", OnnxDataType.BOOL, (int[]?)Array.Empty<int>()), Of(y[1]), Of(y[6]) }.Concat(wanted.Select(k => Of(y[k]))).ToArray());
        var rows = wanted.Select(k => all ? Out(shape, Float, k) : Temporary()).ToArray(); Add("Loop", new[] { Reshape(Cast(In(0), OnnxDataType.INT64), L()), "", In(2), In(3) }, new[] { Temporary(), Temporary() }.Concat(rows).ToArray()); With(("body", body)); if (all) return;
        object missing = Less(Side(1, 0), Reshape(Cast(In(0), OnnxDataType.INT64), L(1))); string pads = Sizes(0L, 0L, 0L, missing, 0L, 0L); for (int i = 0; i < rows.Length; i++) Do("Pad", new[] { rows[i], pads }, Out(shape, Float, wanted[i]));       // zero behind the last step
    }

    private void GruCell()
    {
        string x = In(0), state = In(1), both = Temporary(), r = Temporary(), u = Temporary(); string Layer(string right, int w, int b) => Do("Add", new[] { Do("MatMul", new[] { Do("Concat", new[] { x, right }, null, ("axis", 1L)), In(w) }), In(b) });
        Do("Sigmoid", new[] { Layer(state, 2, 4) }, both); Add("Split", new[] { both }, new[] { r, u }, ("axis", 1L), ("num_outputs", 2L)); string c = Do("Tanh", new[] { Layer(Do("Mul", new[] { state, r }), 3, 5) });
        string h = Do("Add", new[] { Do("Mul", new[] { u, state }), Do("Mul", new[] { Do("Sub", new[] { Number(1), u }), c }) }); var y = new[] { r, u, c, h }; for (int k = 0; k < 4; k++) if (Wanted(k)) Do("Identity", new[] { y[k] }, Out(Sides(1), Float, k));
    }

    /// <summary>The best class of every step, without the blanks and, if wanted, without repetitions: as the places, values and shape of a table with a row for each text, and the sum of the best scores.</summary>
    private void GreedyTexts()
    {
        var x = Sides(0); int steps = x?[0] ?? -1, texts = x?[1] ?? -1; if (x is not { Length: 3 } || x[2] < 1) throw No("an unknown number of classes"); long blank = Int("blank_index", -1); if (blank < 0) blank += x[2];
        string best = Turn(Do("ArgMax", new[] { In(0) }, null, ("axis", 2L), ("keepdims", 0L)), L(1, 0)), inside = Do("Less", new[] { Count(Side(0, 0), L(1, -1)), Do("Unsqueeze", new[] { Cast(In(1), OnnxDataType.INT64), Ints(1) }) }), keep = Do("And", new[] { inside, Do("Not", new[] { Do("Equal", new[] { best, Number(blank, OnnxDataType.INT64) }) }) });
        if (Flag("merge_repeated")) keep = Do("And", new[] { keep, Do("Not", new[] { Do("Equal", new[] { best, Slice(Do("Pad", new[] { best, Ints(0, 1, 0, 0), Number(-1, OnnxDataType.INT64) }), L(0), L(-1), L(1)) }) }) });
        string count = Do("CumSum", new[] { Cast(keep, OnnxDataType.INT64), Number(1, OnnxDataType.INT64) }), at = Turn(Do("NonZero", new[] { keep }), L(1, 0)), place = Do("Sub", new[] { Do("GatherND", new[] { count, at }), Number(1, OnnxDataType.INT64) });
        Do("Concat", new[] { Slice(at, L(0), L(1), L(1)), Do("Unsqueeze", new[] { place, Ints(1) }) }, Out(new[] { -1, 2 }, Int64), ("axis", 1L)); Do("GatherND", new[] { best, at }, Out(new[] { -1 }, Int64, 1));
        Do("Concat", new[] { Text(Side(0, 1)), Reshape(Do("ReduceMax", new[] { count }, null, ("keepdims", 0L)), L(1)) }, Out(new[] { 2 }, Int64, 2), ("axis", 0L));
        Do("Neg", new[] { Do("ReduceSum", new[] { Do("Where", new[] { inside, Turn(Do("ReduceMax", new[] { In(0), Ints(2) }, null, ("keepdims", 0L)), L(1, 0)), Number(0) }), Ints(1) }, null, ("keepdims", 1L)) }, Out(new[] { texts, 1 }, Float, 3));
    }
}
