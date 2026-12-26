using SpawnDev.ILGPU.ML.Onnx;

namespace SpawnDev.ILGPU.ML.TensorFlow;

// What each operator becomes. A file may leave out an attribute that has its default value: the defaults here are those of TensorFlow's operator definitions.
internal sealed partial class TFOperators
{
    private void Translate()
    {
        switch (_node.Op)
        {
            // ends of the graph, and nodes that only pass on what they get
            case "Placeholder" or "PlaceholderV2": Give(0, Ask(_node.Name, _node.GetAttrType("dtype", Float), _common.Options.Inputs?.FirstOrDefault(i => _scope.Reference(i.Key) == (_node.Name, 0, false)).Value ?? _node.GetAttrShape("shape") ?? Said(0))); break;
            case "Const": Constant(); break;
            case "Identity" or "ReadVariableOp" or "StopGradient" or "PreventGradient" or "CheckNumerics" or "CheckNumericsV2" or "Snapshot" or "PlaceholderWithDefault" or "Print" or "DebugIdentity" or "DebugGradientIdentity" or "RefIdentity" or "_Retval": Same(); break;
            case "IdentityN": for (int k = 0; k < _in.Length; k++) Same(k, k); break;
            case "EnsureShape":
                {
                    var said = _node.GetAttrShape("shape"); var have = Sides(0); string name = Value(0); if (said != null) _common.Values[name] = (Kind(0), have == null ? said : have.Length == said.Length ? have.Zip(said, (h, s) => h < 0 ? s : h).ToArray() : throw Wrong("gets another number of dimensions"));
                    Same(); break;
                }

            // input pipelines: what they deliver are the inputs of the model
            case "IteratorV2" or "Iterator" or "OneShotIterator" or "FIFOQueueV2" or "RandomShuffleQueueV2" or "PaddingFIFOQueueV2": Note(Named(0), 20, Array.Empty<int>()); Give(0, Named(0)); break;
            case "IteratorGetNext" or "QueueDequeueV2" or "QueueDequeueManyV2" or "QueueDequeueUpToV2":
                {
                    var types = _node.Attributes.GetValueOrDefault(_node.Op[0] == 'I' ? "output_types" : "component_types")?.Types ?? throw Wrong("does not say what it gives"); var shapes = _node.Attributes.GetValueOrDefault("output_shapes")?.Shapes;
                    for (int k = 0; k < types.Length; k++) if (Wanted(k)) Give(k, Ask(Named(k), types[k], shapes != null && k < shapes.Length ? shapes[k] : Said(k))); break;
                }

            // element by element
            case "Abs" or "Neg" or "Exp" or "Log" or "Sqrt" or "Sin" or "Cos" or "Tan" or "Asin" or "Acos" or "Atan" or "Sinh" or "Cosh" or "Asinh" or "Acosh" or "Atanh" or "Tanh" or "Sigmoid" or "Erf" or "Floor" or "Ceil" or "Sign" or "Relu" or "Softplus" or "Softsign"
                or "Expm1" or "Log1p" or "Round" or "Reciprocal" or "Elu" or "Selu": One(_node.Op); break;
            case "Rint": One("Round"); break;
            case "Inv": One("Reciprocal"); break;
            case "Rsqrt": Do("Reciprocal", new[] { Do("Sqrt", new[] { In(0) }) }, Out(Sides(0))); break;
            case "Square": Do("Mul", new[] { In(0), In(0) }, Out(Sides(0))); break;
            case "Relu6": One("Clip", ("min", 0.0), ("max", 6.0)); break;
            case "LeakyRelu": One("LeakyRelu", ("alpha", Real("alpha", 0.2f))); break;
            case "IsNan": Do("IsNaN", new[] { In(0) }, Out(Sides(0), Bool)); break;
            case "IsInf": Do("IsInf", new[] { In(0) }, Out(Sides(0), Bool)); break;
            case "IsFinite": Do("Not", new[] { Do("Or", new[] { Do("IsInf", new[] { In(0) }), Do("IsNaN", new[] { In(0) }) }) }, Out(Sides(0), Bool)); break;
            case "LogicalNot": One("Not"); break;
            case "Invert": One("BitwiseNot"); break;
            case "Cast": Convert(); break;
            case "Bitcast": Do("BitCast", new[] { In(0) }, Out(Sides(0), _node.GetAttrType("type")), ("to", (long)OnnxOf(_node.GetAttrType("type")))); break;
            case "ZerosLike": Do("Expand", new[] { Number(0, OnnxOf(Kind(0))), Do("Shape", new[] { In(0) }) }, Out(Sides(0))); break;
            case "OnesLike": Do("Expand", new[] { Number(1, OnnxOf(Kind(0))), Do("Shape", new[] { In(0) }) }, Out(Sides(0))); break;

            // two values
            case "Add" or "AddV2": Two("Add"); break;
            case "Sub" or "Mul" or "Pow": Two(_node.Op); break;
            case "RealDiv" or "Div" or "TruncateDiv": Two("Div"); break;
            case "FloorDiv": { string y = Out(Wide(0, 1)); if (Whole(0)) Floored(In(0), In(1), y); else Do("Floor", new[] { Do("Div", new[] { In(0), In(1) }) }, y); break; }
            case "FloorMod": { string y = Out(Wide(0, 1)); if (Whole(0)) Do("Mod", new[] { In(0), In(1) }, y); else FloorMod(In(0), In(1), y); break; }
            case "Mod" or "TruncateMod": Two("Mod", 0, ("fmod", 1L)); break;
            case "Maximum": Two("Max"); break;
            case "Minimum": Two("Min"); break;
            case "SquaredDifference": { string d = Do("Sub", new[] { In(0), In(1) }); Do("Mul", new[] { d, d }, Out(Wide(0, 1))); break; }
            case "DivNoNan" or "MulNoNan" or "Xdivy" or "Xlogy" or "Xlog1py":       // 0 where the one of them is 0, whatever the other is
                {
                    int zero = _node.Op is "DivNoNan" or "MulNoNan" ? 1 : 0; string right = _node.Op switch { "Xlogy" => Do("Log", new[] { In(1) }), "Xlog1py" => Do("Log1p", new[] { In(1) }), _ => In(1) };
                    Do("Where", new[] { Do("Equal", new[] { In(zero), Number(0) }), Number(0), Do(_node.Op is "DivNoNan" or "Xdivy" ? "Div" : "Mul", new[] { In(0), right }) }, Out(Wide(0, 1))); break;
                }
            case "Atan2": Atan2(In(0), In(1), Out(Wide(0, 1))); break;
            case "Equal" or "Less" or "Greater": Two(_node.Op, Bool); break;
            case "LessEqual": Two("LessOrEqual", Bool); break;
            case "GreaterEqual": Two("GreaterOrEqual", Bool); break;
            case "NotEqual": Do("Not", new[] { Do("Equal", new[] { In(0), In(1) }) }, Out(Wide(0, 1), Bool)); break;
            case "ApproximateEqual": Do("Less", new[] { Do("Abs", new[] { Do("Sub", new[] { In(0), In(1) }) }), Number(Real("tolerance", 1e-5f)) }, Out(Wide(0, 1), Bool)); break;
            case "LogicalAnd": Two("And"); break;
            case "LogicalOr": Two("Or"); break;
            case "BitwiseAnd" or "BitwiseOr" or "BitwiseXor": Two(_node.Op); break;
            case "LeftShift": Two("BitShift", 0, ("direction", "LEFT")); break;
            case "RightShift": Two("BitShift", 0, ("direction", "RIGHT")); break;
            case "AddN" or "AccumulateNV2": { var all = All(); string y = Out(Sides(0)); if (all.Length == 1) Do("Identity", all, y); else Do("Sum", all, y); break; }
            case "ClipByValue": Do("Min", new[] { Do("Max", new[] { In(0), In(1) }), In(2) }, Out(Wide(0, 1, 2))); break;
            case "SelectV2": Do("Where", new[] { In(0), In(1), In(2) }, Out(Wide(0, 1, 2), Kind(1))); break;
            case "Select":
                {
                    string condition = In(0); int[]? c = Sides(0), x = Sides(1);       // a list of conditions: one a row
                    if (c is not { Length: 0 } && !(c != null && x != null && c.Length == x.Length)) condition = x != null && c is { Length: 1 } ? Reshape(condition, L(-1).Concat(Enumerable.Repeat(1L, x.Length - 1)).ToArray()) : throw No("a condition of which the file does not say how many dimensions it has");
                    Do("Where", new[] { condition, In(1), In(2) }, Out(x, Kind(1))); break;
                }
            case "Betainc" or "Igamma" or "Igammac" or "Zeta" or "Polygamma": throw NotTranslated();

            // over some axes
            case "Mean": Reduce("ReduceMean"); break;
            case "Sum": Reduce("ReduceSum"); break;
            case "Prod": Reduce("ReduceProd"); break;
            case "Max" or "Any": Reduce("ReduceMax"); break;
            case "Min" or "All": Reduce("ReduceMin"); break;
            case "EuclideanNorm": Reduce("ReduceL2"); break;
            case "ArgMax" or "ArgMin":
                {
                    long axis = Has(1) ? Few(1, "an axis")[0] : 0; var x = Sides(0); Do(_node.Op, new[] { In(0) }, Out(x == null ? null : x.Where((_, d) => d != Axis(axis, x.Length)).ToArray(), _node.GetAttrType("output_type", Int64)), ("axis", axis), ("keepdims", 0L)); break;
                }
            case "Cumsum" or "Cumprod" or "CumulativeLogsumexp":
                Do(_node.Op switch { "Cumsum" => "CumSum", "Cumprod" => "CumProd", _ => "LogCumSumExp" }, _node.Op[4] == 'l' ? new[] { In(0) } : new[] { In(0), In(1) }, Out(Sides(0)), ("axis", _node.Op[4] == 'l' ? (long)One(1, "an axis") : 0L), ("exclusive", Flag("exclusive") ? 1L : 0L), ("reverse", Flag("reverse") ? 1L : 0L)); break;
            case "L2Loss": Do("Mul", new[] { Do("ReduceSumSquare", new[] { In(0) }, null, ("keepdims", 0L)), Number(.5) }, Out(Array.Empty<int>())); break;
            case "Softmax" or "LogSoftmax": One(_node.Op, ("axis", -1L)); break;
            case "SoftmaxCrossEntropyWithLogits" or "SparseSoftmaxCrossEntropyWithLogits": CrossEntropy(_node.Op[1] == 'p'); break;

            // matrices
            case "MatMul" or "BatchMatMul" or "BatchMatMulV2" or "BatchMatMulV3" or "_FusedMatMul": Product(); break;
            case "Einsum": Do("Einsum", All(), Out(null), ("equation", _node.GetAttrString("equation"))); break;
            case "Cross":
                {
                    string Turned(int k, params long[] order) => Do("Gather", new[] { In(k), Ints(order) }, null, ("axis", -1L));
                    Do("Sub", new[] { Do("Mul", new[] { Turned(0, 1, 2, 0), Turned(1, 2, 0, 1) }), Do("Mul", new[] { Turned(0, 2, 0, 1), Turned(1, 1, 2, 0) }) }, Out(Sides(0))); break;
                }
            case "MatrixInverse": if (Flag("adjoint")) throw No("adjoint"); One("Inverse"); break;
            case "MatrixDeterminant": Do("Det", new[] { In(0) }, Out(Sides(0)?[..^2])); break;
            case "MatrixBandPart": Band(); break;
            case "MatrixDiag" or "MatrixDiagV2" or "MatrixDiagV3" or "MatrixDiagPart" or "MatrixDiagPartV2" or "MatrixDiagPartV3" or "MatrixSetDiag" or "MatrixSetDiagV2" or "MatrixSetDiagV3": Diagonal(); break;

            // convolutions, pools, normalisation
            case "Conv2D" or "_FusedConv2D": Convolution(false, 2); break;
            case "DepthwiseConv2dNative" or "_FusedDepthwiseConv2dNative": Convolution(true, 2); break;
            case "Conv3D": Convolution(false, 3); break;
            case "Conv2DBackpropInput": TransposedConvolution(false, 2); break;
            case "DepthwiseConv2dNativeBackpropInput": TransposedConvolution(true, 2); break;
            case "Conv3DBackpropInputV2": TransposedConvolution(false, 3); break;
            case "AvgPool": Pool("AveragePool", 2); break;
            case "MaxPool" or "MaxPoolV2": Pool("MaxPool", 2); break;
            case "AvgPool3D": Pool("AveragePool", 3); break;
            case "MaxPool3D": Pool("MaxPool", 3); break;
            case "MaxPoolWithArgmax": PoolWithPlaces(); break;
            case "BiasAdd" or "BiasAddV1":
                {
                    int[]? x = Sides(0); bool first = _node.Op == "BiasAdd" && !Last; string bias = In(1); if (first && (x?.Length ?? 4) is > 2 and var rank) bias = Fixed(1) is { } v ? Constant(new[] { v.Length }.Concat(Enumerable.Repeat(1, rank - 2)).ToArray(), v, OnnxOf(Kind(1))) : Reshape(bias, L(-1).Concat(Enumerable.Repeat(1L, rank - 2)).ToArray());
                    Do("Add", new[] { In(0), bias }, Out(x)); break;
                }
            case "FusedBatchNorm" or "FusedBatchNormV2" or "FusedBatchNormV3": BatchNorm(); break;
            case "BatchNormWithGlobalNormalization": OldBatchNorm(); break;
            case "LRN":
                {
                    long size = 2 * Int("depth_radius", 5) + 1;       // ONNX divides alpha by the number of channels it looks at
                    Turn(Do("LRN", new[] { Turn(In(0), L(0, 3, 1, 2)) }, null, ("size", size), ("alpha", Real("alpha", 1) * size), ("beta", Real("beta", .5)), ("bias", Real("bias", 1))), L(0, 2, 3, 1), Out(Sides(0))); break;
                }
            case "Dilation2D": Dilation(); break;
            case "ExtractImagePatches": Patches(); break;

            // shapes
            case "Reshape":
                {
                    int[]? to = Partly(1) is { } p ? Resolved(p, Sides(0)) : Sides(1) is { Length: 1 } n && n[0] is >= 0 and <= MostSides ? Unknown(n[0]) : null; string y = Out(to);
                    if (Few(1) is { } shape) Reshape(In(0), shape, y); else if (to != null && to.Count(d => d < 0) == 1 && !to.Contains(0)) Reshape(In(0), L(to), y); else Do("Reshape", new[] { In(0), In(1) }, y, ("allowzero", 1L));
                    break;
                }
            case "ExpandDims": { long axis = Few(1, "an axis")[0]; var x = Sides(0); Do("Unsqueeze", new[] { In(0), Ints(axis) }, Out(x == null ? null : x.Take(Axis(axis, x.Length + 1)).Append(1).Concat(x.Skip(Axis(axis, x.Length + 1))).ToArray())); break; }
            case "Squeeze":
                {
                    var axes = _node.GetAttrInts("squeeze_dims") ?? _node.GetAttrInts("axis"); var x = Sides(0); if (axes is not { Length: > 0 }) { Do("Squeeze", new[] { In(0) }, Out(x == null || x.Any(d => d < 0) ? null : x.Where(d => d != 1).ToArray())); break; }
                    Do("Squeeze", new[] { In(0), Ints(axes) }, Out(x == null ? null : x.Where((_, d) => !axes.Any(a => Axis(a, x.Length) == d)).ToArray())); break;
                }
            case "Transpose" or "ConjugateTranspose": { var order = Few(1, "a permutation"); var x = Sides(0); if (x != null && order.Length != x.Length) throw Wrong("has a permutation of another length"); Turn(In(0), order, Out(x == null ? Unknown(order.Length) : order.Select(d => x[Axis(d, x.Length)]).ToArray())); break; }
            case "VarIsInitializedOp" or "IsVariableInitialized": OutConstant(new[] { 1f }, Array.Empty<int>(), Bool); break;
            case "Shape" or "VariableShape": Do("Shape", new[] { In(0) }, Out(new[] { Sides(0)?.Length ?? -1 }, _node.GetAttrType("out_type", Int32))); break;
            case "ShapeN": for (int k = 0; k < _in.Length; k++) Do("Shape", new[] { In(k) }, Out(new[] { Sides(k)?.Length ?? -1 }, _node.GetAttrType("out_type", Int32), k)); break;
            case "Size": Do("Size", new[] { In(0) }, Out(Array.Empty<int>(), _node.GetAttrType("out_type", Int32))); break;
            case "Rank": Do("Size", new[] { Do("Shape", new[] { In(0) }) }, Out(Array.Empty<int>(), Int32)); break;
            case "Pack" or "ParallelConcat":
                {
                    long axis = Int("axis"); int[]? x = null; for (int k = 0; k < _in.Length && x == null; k++) x = Sides(k); if (_node.Op == "ParallelConcat") { Do("Concat", All(), Out(_node.GetAttrShape("shape")), ("axis", 0L)); break; }
                    var parts = All().Select(v => Do("Unsqueeze", new[] { v, Ints(axis) })).ToArray(); string y = Out(x == null ? null : x.Take(Axis(axis, x.Length + 1)).Append(_in.Length).Concat(x.Skip(Axis(axis, x.Length + 1))).ToArray()); if (parts.Length == 1) Do("Identity", parts, y); else Do("Concat", parts, y, ("axis", axis)); break;
                }
            case "Unpack":
                {
                    long axis = Int("axis"), n = Int("num"); if (n is < 1 or > 65536) throw No($"{n} parts"); var x = Sides(0); var part = x?.Where((_, d) => d != Axis(axis, x.Length)).ToArray(); var parts = Enumerable.Range(0, (int)n).Select(_ => Temporary()).ToArray(); Add("Split", new[] { In(0) }, parts, ("axis", axis), ("num_outputs", n));
                    for (int k = 0; k < n; k++) Do("Squeeze", new[] { parts[k], Ints(axis) }, Out(part, 0, k)); break;
                }
            case "Split":
                {
                    long axis = Few(0, "an axis")[0], n = Int("num_split"); if (n is < 1 or > 65536) throw No($"{n} parts"); var x = Sides(1); int side = x == null ? -1 : x[Axis(axis, x.Length)]; if (side >= 0 && side % n != 0) throw Wrong($"cuts {side} into {n} parts");
                    var part = x == null ? null : With(x, Axis(axis, x.Length), side < 0 ? -1 : side / (int)n); if (n == 1) { Same(1); break; } Add("Split", new[] { In(1) }, Enumerable.Range(0, (int)n).Select(k => Out(part, Kind(1), k)).ToArray(), ("axis", axis), ("num_outputs", n)); break;
                }
            case "SplitV":
                {
                    long axis = Few(2, "an axis")[0]; var sizes = Few(1, "the sizes of the parts"); var x = Sides(0); int open = Array.IndexOf(sizes, -1L), side = x == null ? -1 : x[Axis(axis, x.Length)]; if (open >= 0 && side >= 0) { sizes[open] = side - (sizes.Sum() + 1); open = -1; } if (sizes.Where((_, i) => i != open).Any(s => s < 0)) throw Wrong("cuts off more than there is");
                    string Part(int k) => Out(x == null ? null : With(x, Axis(axis, x.Length), k == open ? -1 : (int)sizes[k]), 0, k); if (open < 0) { Add("Split", new[] { In(0), Ints(sizes) }, Enumerable.Range(0, sizes.Length).Select(Part).ToArray(), ("axis", axis)); break; }
                    for (int k = 0; k < sizes.Length; k++) { long before = sizes.Take(k).Sum(), after = sizes.Skip(k + 1).Sum(); if (k > open) before = -(after + sizes[k]); Slice(In(0), L(before), L(k < open ? before + sizes[k] : after == 0 ? End : -after), L(axis), null, Part(k)); }
                    break;
                }
            case "Concat" or "ConcatV2":
                {
                    int from = _node.Op == "Concat" ? 1 : 0, n = _in.Length - 1; long axis = Few(from == 1 ? 0 : n, "an axis")[0]; int[]? y = null; for (int k = from; k < from + n; k++) if (Sides(k) is { } s) { y ??= (int[])s.Clone(); if (s.Length != y.Length) throw Wrong("puts values with different numbers of dimensions together"); for (int d = 0; d < s.Length; d++) if (y[d] < 0) y[d] = s[d]; }
                    if (y != null) { int a = Axis(axis, y.Length), sum = 0; for (int k = from; k < from + n; k++) sum = sum < 0 || Sides(k) is not { } s || s[a] < 0 ? -1 : sum + s[a]; y[a] = sum; }
                    if (n == 1) Same(from); else Do("Concat", Enumerable.Range(from, n).Select(In).ToArray(), Out(y, Kind(from)), ("axis", axis)); break;
                }
            case "Fill": Do("Expand", new[] { In(1), In(0) }, Out(Partly(0) is { } f ? Resolved(f, null) : Sides(0) is { Length: 1 } m && m[0] is >= 0 and <= MostSides ? Unknown(m[0]) : null, Kind(1))); break;
            case "BroadcastTo": Do("Expand", new[] { In(0), In(1) }, Out(Partly(1) is { } t ? Resolved(t, null) : Sides(1) is { Length: 1 } l && l[0] is >= 0 and <= MostSides ? Unknown(l[0]) : null)); break;
            case "BroadcastArgs":
                {
                    int a = Sides(0) is { Length: 1 } p ? p[0] : -1, b = Sides(1) is { Length: 1 } q ? q[0] : -1; if (a < 0 || b < 0) throw No("shapes of unknown length"); SpreadShapes(In(0), a, In(1), b, OnnxOf(Kind(0)), Out(new[] { Math.Max(a, b) })); break;
                }
            case "Tile": { var by = Partly(1); var x = Sides(0); Do("Tile", new[] { In(0), In(1) }, Out(x == null || by == null ? Unknown(x?.Length) : x.Zip(by, (d, b) => d < 0 || float.IsNaN(b) ? -1 : checked((int)(d * b))).ToArray())); break; }
            case "Pad" or "PadV2" or "MirrorPad": Pad(); break;
            case "Slice":
                {
                    var from = Few(1); var size = Few(2); var x = Sides(0); var known = Partly(2); int[]? shape = Unknown(x?.Length ?? known?.Length); if (shape != null && known != null) for (int d = 0; d < shape.Length; d++) shape[d] = float.IsNaN(known[d]) ? -1 : known[d] >= 0 ? (int)known[d] : x != null && x[d] >= 0 && from != null ? x[d] - (int)from[d] : -1;
                    string y = Out(shape); if (from != null && size != null) { Slice(In(0), from, from.Zip(size, (f, s) => s < 0 ? End : f + s).ToArray(), Enumerable.Range(0, from.Length).Select(i => (long)i).ToArray(), null, y); break; }
                    int type = OnnxOf(Kind(1)); string end = Do("Where", new[] { Do("Less", new[] { In(2), Number(0, type) }), Number(End, type), Do("Add", new[] { In(1), In(2) }) }); Do("Slice", new[] { In(0), In(1), end }, y); break;
                }
            case "StridedSlice": StridedSlice(); break;
            case "ReverseV2": { var axes = Few(1, "axes"); Slice(In(0), Array.ConvertAll(axes, _ => -1L), Array.ConvertAll(axes, _ => (long)-End), axes, Array.ConvertAll(axes, _ => -1L), Out(Sides(0))); break; }
            case "Reverse": { var turn = Few(1, "axes"); var axes = Enumerable.Range(0, turn.Length).Where(d => turn[d] != 0).Select(d => (long)d).ToArray(); if (axes.Length == 0) Same(); else Slice(In(0), Array.ConvertAll(axes, _ => -1L), Array.ConvertAll(axes, _ => (long)-End), axes, Array.ConvertAll(axes, _ => -1L), Out(Sides(0))); break; }
            case "ReverseSequence":
                {
                    int time = (int)Int("seq_dim"), batch = (int)Int("batch_dim"); if (time < 0 || batch < 0 || time == batch) throw Wrong("has no two axes"); if (time + batch == 1) { Do("ReverseSequence", new[] { In(0), In(1) }, Out(Sides(0)), ("time_axis", (long)time), ("batch_axis", (long)batch)); break; }
                    int rank = Rank(0); if (time >= rank || batch >= rank) throw Wrong("has an axis behind the last"); var order = new[] { batch, time }.Concat(Enumerable.Range(0, rank).Where(d => d != batch && d != time)).ToArray();
                    Turn(Do("ReverseSequence", new[] { Turn(In(0), L(order)), In(1) }, null, ("time_axis", 1L), ("batch_axis", 0L)), Enumerable.Range(0, rank).Select(d => (long)Array.IndexOf(order, d)).ToArray(), Out(Sides(0))); break;
                }
            case "Roll":
                {
                    long[] by = Few(1, "a shift"), axes = Few(2, "an axis"); var x = Sides(0); string y = In(0); if (by.Length != axes.Length) throw Wrong("has not as many shifts as axes"); var moves = new List<(long By, long Axis)>();
                    for (int i = 0; i < by.Length; i++) { long s = by[i]; if (x != null && x[Axis(axes[i], x.Length)] is > 0 and var n) s = (s % n + n) % n; if (s != 0) moves.Add((s, axes[i])); } if (moves.Count == 0) { Same(); break; }
                    for (int i = 0; i < moves.Count; i++) { var (s, axis) = moves[i]; y = Do("Concat", new[] { Slice(y, L(-s), L(End), L(axis)), Slice(y, L(0), L(-s), L(axis)) }, i == moves.Count - 1 ? Out(x) : null, ("axis", axis)); }
                    break;
                }
            case "SpaceToBatchND" or "SpaceToBatch" or "BatchToSpaceND" or "BatchToSpace":
                {
                    bool toBatch = _node.Op[0] == 'S', listed = _node.Op.EndsWith("ND"); var x = Sides(0) ?? throw No("a picture of which the file does not say how many dimensions it has"); var block = listed ? Few(1, "a block size") : L(Int("block_size"), Int("block_size")); var edges = Few(listed ? 2 : 1, "paddings");
                    if (block.Length >= x.Length || edges.Length != 2 * block.Length || block.Any(b => b < 1)) throw Wrong("has blocks that do not fit the picture"); int all = (int)block.Aggregate(1L, (a, b) => checked(a * b)); var y = (int[])x.Clone(); if (y[0] >= 0) y[0] = toBatch ? checked(y[0] * all) : y[0] / all;
                    for (int d = 0; d < block.Length; d++) if (y[1 + d] >= 0) { long pad = edges[2 * d] + edges[2 * d + 1]; y[1 + d] = checked((int)(toBatch ? (y[1 + d] + pad) / block[d] : y[1 + d] * block[d] - pad)); }
                    Blocks(In(0), x, block, edges, toBatch, Out(y)); break;
                }
            case "SpaceToDepth" or "DepthToSpace":
                {
                    long b = Int("block_size"); if (b < 1 || _node.GetAttrString("data_format", "NHWC") == "NCHW_VEC_C") throw No("this layout"); int[]? x = Sides(0), y = null; int h = Last ? 1 : 2, c = Last ? 3 : 1; int n = (int)b; bool deeper = _node.Op[0] == 'S';
                    if (x != null) { if (x.Length != 4) throw Wrong("gets no picture"); y = (int[])x.Clone(); for (int d = h; d < h + 2; d++) y[d] = x[d] < 0 ? -1 : deeper ? x[d] / n : x[d] * n; y[c] = x[c] < 0 ? -1 : deeper ? x[c] * n * n : x[c] / (n * n); }
                    string z = Do(_node.Op, new[] { Last ? Turn(In(0), L(0, 3, 1, 2)) : In(0) }, Last ? null : Out(y), ("blocksize", b)); if (Last) Turn(z, L(0, 2, 3, 1), Out(y)); break;
                }
            case "InvertPermutation":
                {
                    if (Few(0) is { } p) { var y = new float[p.Length]; for (int i = 0; i < p.Length; i++) y[p[i] >= 0 && p[i] < p.Length ? p[i] : throw Wrong("gets no permutation")] = i; OutConstant(y, new[] { y.Length }, Kind(0)); break; }
                    object n = Side(0, 0); int type = OnnxOf(Kind(0)); Do("ScatterElements", new[] { Do("Expand", new[] { Number(0, type), Text(n) }), In(0), Count(n, L(-1), type) }, Out(Sides(0)), ("axis", 0L)); break;
                }

            // numbers in a row
            case "Range": Do("Range", new[] { In(0), In(1), In(2) }, Out(new[] { -1 })); break;
            case "LinSpace":
                {
                    long n = Few(2, "a number of values")[0]; if (n < 1) throw Wrong($"asks for {n} values"); if (n == 1) { Reshape(In(0), L(1), Out(new[] { 1 })); break; }
                    string step = Do("Div", new[] { Do("Sub", new[] { In(1), In(0) }), Number(n - 1) }), y = Do("Add", new[] { In(0), Do("Mul", new[] { Count(n, L(-1), OnnxDataType.FLOAT), step }) }); Do("Concat", new[] { Slice(y, L(0), L(-1), L(0)), Reshape(In(1), L(1)) }, Out(new[] { (int)n }), ("axis", 0L)); break;
                }
            case "OneHot": OneHot(); break;

            // choosing, summing up, sorting
            case "Gather" or "GatherV2" or "ResourceGather": Take(_node.Op == "GatherV2" && Has(2) ? Few(2, "an axis")[0] : 0, _node.Op != "Gather" ? Int("batch_dims") : 0); break;
            case "GatherNd" or "ResourceGatherNd": { int[]? x = Sides(0), at = Sides(1); Do("GatherND", new[] { In(0), In(1) }, Out(x == null || at is not { Length: > 0 } || at[^1] < 0 ? null : at[..^1].Concat(x.Skip(at[^1])).ToArray())); break; }
            case "ScatterNd": { int type = OnnxOf(Kind(1)); Do("ScatterND", new[] { Do("Expand", new[] { Number(0, type), In(2) }), In(0), In(1) }, Out(Partly(2) is { } s ? Resolved(s, null) : null, Kind(1)), ("reduction", "add")); break; }
            case "TensorScatterUpdate" or "TensorScatterAdd" or "TensorScatterMax" or "TensorScatterMin": Do("ScatterND", new[] { In(0), In(1), In(2) }, Out(Sides(0)), ("reduction", _node.Op[13..] switch { "Update" => "none", "Add" => "add", "Max" => "max", _ => "min" })); break;
            case "TensorScatterSub": Do("ScatterND", new[] { In(0), In(1), Do("Neg", new[] { In(2) }) }, Out(Sides(0)), ("reduction", "add")); break;
            case "SparseToDense":
                {
                    int[] at = Sides(0) ?? throw No("places of which the file does not say how many dimensions they have"); object n = at.Length == 0 ? 1L : Side(0, 0); string places = at.Length == 2 ? In(0) : Shaped(In(0), new[] { n, 1L }), what = Sides(2) is { Length: 1 } ? In(2) : Do("Expand", new[] { In(2), Text(n) });
                    Do("ScatterND", new[] { Do("Expand", new[] { In(3), In(1) }), places, what }, Out(Partly(1) is { } s ? Resolved(s, null) : null, Kind(2))); break;
                }
            case "UnsortedSegmentSum" or "UnsortedSegmentProd" or "UnsortedSegmentMax" or "UnsortedSegmentMin" or "SegmentSum" or "SegmentMean" or "SegmentProd" or "SegmentMax" or "SegmentMin" or "SegmentSumV2" or "SegmentProdV2" or "SegmentMaxV2" or "SegmentMinV2"
                or "SparseSegmentSum" or "SparseSegmentMean" or "SparseSegmentSqrtN" or "SparseSegmentSumWithNumSegments" or "SparseSegmentMeanWithNumSegments" or "SparseSegmentSqrtNWithNumSegments": Segments(); break;
            case "DynamicStitch" or "ParallelDynamicStitch": Stitch(); break;
            case "DynamicPartition":
                {
                    int rank = Rank(1); long n = Int("num_partitions"); if (n is < 1 or > 65536) throw No($"{n} parts"); var rest = Sides(0) is { } x ? x.Skip(rank).Prepend(-1).ToArray() : null;
                    for (int k = 0; k < n; k++) if (Wanted(k)) Do("GatherND", new[] { In(0), Turn(Do("NonZero", new[] { Do("Equal", new[] { In(1), Number(k, OnnxOf(Kind(1))) }) }), L(1, 0)) }, Out(rest, 0, k)); break;
                }
            case "Where": Turn(Do("NonZero", new[] { In(0) }), L(1, 0), Out(new[] { -1, Sides(0)?.Length ?? -1 }, Int64)); break;
            case "TopK" or "TopKV2" or "NthElement": Best(); break;
            case "Unique" or "UniqueV2" or "UniqueWithCounts" or "UniqueWithCountsV2":
                {
                    int index = _node.GetAttrType("out_idx", Int32); var a = new List<(string, object)> { ("sorted", 0L) }; int[]? x = Sides(0), y = new[] { -1 }; if (_node.Op.EndsWith("V2") && Few(1, "an axis") is { Length: 1 } axis) { a.Add(("axis", axis[0])); y = x == null ? null : With(x, Axis(axis[0], x.Length), -1); }
                    Add("Unique", new[] { In(0) }, _node.Op.Contains("Counts") ? new[] { Out(y), "", Out(new[] { -1 }, index, 1), Out(new[] { -1 }, index, 2) } : new[] { Out(y), "", Out(new[] { -1 }, index, 1) }, a.ToArray()); break;
                }
            case "ListDiff":
                {
                    string there = Do("Equal", new[] { Do("Unsqueeze", new[] { In(0), Ints(1) }), Do("Unsqueeze", new[] { In(1), Ints(0) }) }), left = Do("Equal", new[] { Do("ReduceSum", new[] { Cast(there, OnnxDataType.INT32), Ints(1) }, null, ("keepdims", 0L)), Number(0, OnnxDataType.INT32) });
                    string at = Reshape(Do("NonZero", new[] { left }), L(-1)); Do("GatherND", new[] { In(0), Do("Unsqueeze", new[] { at, Ints(1) }) }, Out(new[] { -1 })); int index = _node.GetAttrType("out_idx", Int32); Cast(at, OnnxOf(index), Out(new[] { -1 }, index, 1)); break;
                }
            case "InTopK" or "InTopKV2": InBest(); break;
            case "Bincount" or "DenseBincount": Bins(); break;
            case "Bucketize": Buckets(In(0), Whole(0), Constant(new[] { _node.Attributes.GetValueOrDefault("boundaries")?.Floats?.Length ?? 0 }, _node.Attributes.GetValueOrDefault("boundaries")?.Floats ?? Array.Empty<float>()), true, Out(Sides(0), Int32)); break;
            case "NonMaxSuppression" or "NonMaxSuppressionV2" or "NonMaxSuppressionV3" or "NonMaxSuppressionV4" or "NonMaxSuppressionV5": Boxes(); break;
            case "CombinedNonMaxSuppression": BoxesOfClasses(); break;

            // pictures
            case "ResizeBilinear" or "ResizeNearestNeighbor" or "ResizeBicubic": Resize(); break;
            case "ResizeArea": ResizeArea(); break;
            case "CropAndResize": Crops(); break;
            case "AdjustContrastv2": { string mean = Do("ReduceMean", new[] { In(0), Ints(-3, -2) }, null, ("keepdims", 1L)); Do("Add", new[] { Do("Mul", new[] { Do("Sub", new[] { In(0), mean }), In(1) }), mean }, Out(Sides(0))); break; }
            case "RGBToHSV": { var (h, _, range, v) = Hue(In(0)); Do("Concat", new[] { h, Saturation(range, v), v }, Out(Sides(0)), ("axis", -1L)); break; }
            case "HSVToRGB": { var c = Channels(In(0)); string range = Do("Mul", new[] { c[1], c[2] }); Coloured(c[0], Do("Sub", new[] { c[2], range }), range, Out(Sides(0))); break; }
            case "AdjustHue": { var (h, low, range, _) = Hue(In(0)); h = Do("Add", new[] { h, In(1) }); Coloured(Do("Sub", new[] { h, Do("Floor", new[] { h }) }), low, range, Out(Sides(0))); break; }
            case "AdjustSaturation": { var (h, _, range, v) = Hue(In(0)); range = Do("Mul", new[] { Do("Clip", new[] { Do("Mul", new[] { Saturation(range, v), In(1) }) }, null, ("min", 0.0), ("max", 1.0)), v }); Coloured(h, Do("Sub", new[] { v, range }), range, Out(Sides(0))); break; }

            // rounding to steps, as training for integers does
            case "FakeQuantWithMinMaxArgs": RoundedToRange(In(0), Real("min", -6), Real("max", 6), (int)Int("num_bits", 8), Flag("narrow_range"), Out(Sides(0))); break;
            case "FakeQuantWithMinMaxVars": RoundedToRange(In(0), One(1, "a range"), One(2, "a range"), (int)Int("num_bits", 8), Flag("narrow_range"), Out(Sides(0))); break;
            case "FakeQuantWithMinMaxVarsPerChannel": RoundedByChannel(); break;
            case "QuantizeAndDequantizeV2" or "QuantizeAndDequantizeV3" or "QuantizeAndDequantizeV4": RoundedBySide(); break;

            // random numbers: of the right distribution, not TensorFlow's sequence
            case "RandomUniform" or "RandomStandardNormal" or "TruncatedNormal" or "RandomUniformInt" or "StatelessRandomUniform" or "StatelessRandomNormal" or "StatelessRandomUniformV2" or "StatelessRandomNormalV2" or "StatelessRandomUniformInt" or "StatelessRandomUniformIntV2"
                or "Multinomial" or "RandomShuffle": Random(); break;

            // functions of the file
            case "PartitionedCall" or "StatefulPartitionedCall": CallFunction(); break;
            case "If" or "StatelessIf": If(); break;
            case "While" or "StatelessWhile": While(); break;

            // recurrent layers as one node
            case "LSTMBlockCell": LstmCell(); break;
            case "BlockLSTM" or "BlockLSTMV2": BlockLstm(); break;
            case "GRUBlockCell": GruCell(); break;
            case "CTCGreedyDecoder": GreedyTexts(); break;

            // branches and loops between the nodes
            case "Merge" or "RefMerge": Merge(); break;
            case "Exit" or "RefExit": Exit(); break;
            case "LoopCond": Same(); break;
            case "Switch" or "RefSwitch" or "Enter" or "RefEnter" or "NextIteration" or "RefNextIteration": throw No("a part of a branch or a loop without its end");

            // lists
            case var list when list.StartsWith("TensorList") || list.StartsWith("TensorArray") || list == "EmptyTensorList": Lists(); break;

            default: throw NotTranslated();
        }
    }

    private bool Last => !_node.GetAttrString("data_format", "NHWC").StartsWith("NC", StringComparison.Ordinal);

    private void Constant()
    {
        if (!_node.Attributes.TryGetValue("value", out var a) || a.Tensor is not { } t) throw Wrong("has no value");
        if (t.Paired && t.Shape.Length < MostSides) { var pairs = t.Decode(ref _common.Spread); Spend(4L * pairs.Length); string name = OutPair(t.Shape); _weights[name] = pairs; _graph.Initializers[name] = t.Shape.Append(2).ToArray(); return; }
        if (OnnxOf(t.DataType) == 0) { Note(Named(0), t.DataType, t.Shape); Give(0, Named(0)); return; }        // text: only what reads it is refused
        if (t.Shape.Length > MostSides) throw Wrong($"has {t.Shape.Length} dimensions");
        if (t.Stored != null && !t.Loaded && ReferenceEquals(_graph, _common.Graph)) { string later = Out(t.Shape, t.DataType); _graph.Initializers[later] = t.Shape; _common.Later[later] = t; return; }        // inside a branch or a loop the graph keeps its constants itself
        var v = t.Decode(ref _common.Spread); Spend(4L * v.Length); OutConstant(v, t.Shape, t.DataType);
    }

    private void Convert()
    {
        int from = OnnxOf(Kind(0)), type = _node.GetAttrType("DstT"), to = OnnxOf(type); if (to == 0) throw No($"a cast to {TFTensor.TypeName(type)}"); if (from == to) { if (Kind(0) == type) Same(); else Do("Identity", new[] { In(0) }, Out(Sides(0), type)); return; } Cast(In(0), to, Out(Sides(0), type));
    }

    /// <summary>What a list of sizes makes of a value: NaN and -1 are sizes the file does not say; the one that is left out follows from the others where they are known.</summary>
    private int[]? Resolved(float[] sizes, int[]? from)
    {
        if (sizes.Length > MostSides) throw Wrong($"makes {sizes.Length} dimensions"); var y = Array.ConvertAll(sizes, s => float.IsNaN(s) ? -1 : s is >= -1 and <= int.MaxValue ? (int)s : throw Wrong($"makes a dimension of {s}")); int open = Array.FindIndex(sizes, s => s == -1);
        if (open >= 0 && from != null && from.All(d => d >= 0) && !sizes.Any(float.IsNaN)) { long all = from.Aggregate(1L, (a, d) => a * d), rest = y.Where((_, i) => i != open).Aggregate(1L, (a, d) => a * d); if (rest > 0 && all % rest == 0) y[open] = (int)(all / rest); }
        return y;
    }

    private void Reduce(string operation)
    {
        var axes = Few(1); var x = Sides(0); bool keep = Flag("keep_dims") || Flag("keepdims"); if (axes is { Length: 0 }) { if (operation == "ReduceL2") One("Abs"); else Same(); return; }       // over no axis: as it is
        int[]? shape = x == null ? null : axes == null ? keep ? Unknown(x.Length) : null : keep ? x.Select((d, i) => axes.Any(a => Axis(a, x.Length) == i) ? 1 : d).ToArray() : x.Where((_, i) => !axes.Any(a => Axis(a, x.Length) == i)).ToArray(); string at = axes != null ? Ints(axes) : In(1), y = Out(shape);
        if (operation != "ReduceMean" || !Whole(0)) { Do(operation, new[] { In(0), at }, y, ("keepdims", keep ? 1L : 0L), ("noop_with_empty_axes", 1L)); return; }
        if (axes == null) throw No("a mean of whole numbers over axes that only the run knows"); object count = 1L; foreach (long a in axes.Select(a => x == null ? a : Axis(a, x.Length)).Distinct()) count = Product(count, Side(0, (int)a));       // rounded to zero
        Do("Div", new[] { Do("ReduceSum", new[] { In(0), at }, null, ("keepdims", keep ? 1L : 0L)), Reshape(Cast(Text(count), OnnxOf(Kind(0))), L()) }, y);
    }

    private void Product()
    {
        bool fused = _node.Op == "_FusedMatMul", flat = fused || _node.Op == "MatMul", a = Flag(flat ? "transpose_a" : "adj_x"), b = Flag(flat ? "transpose_b" : "adj_y"); int[]? x = Sides(0), w = Sides(1), shape = null; string right = In(1);
        if (x is { Length: >= 2 } && w is { Length: >= 2 }) shape = (Spread(x[..^2], w[..^2]) ?? Array.Empty<int>()).Append(a ? x[^1] : x[^2]).Append(b ? w[^2] : w[^1]).ToArray(); else if (flat) shape = new[] { x == null ? -1 : a ? x[^1] : x[^2], w == null ? -1 : b ? w[^2] : w[^1] };
        if (b && Fixed(1) != null && w is { Length: 2 }) { right = Turned(1, new[] { 1, 0 }); b = false; }        // weights: turned once, here
        var then = fused ? _node.Attributes.GetValueOrDefault("fused_ops")?.Strings ?? Array.Empty<string>() : Array.Empty<string>(); int type = Kind(0);
        string Write(string? to) => a || b ? Do("FusedMatMul", new[] { In(0), right }, to, ("transA", a ? 1L : 0L), ("transB", b ? 1L : 0L)) : Do("MatMul", new[] { In(0), right }, to);
        if (then.Length == 0) Write(Out(shape)); else Then(Write(null), then, 2, shape, type);
    }

    /// <summary>What TensorFlow's optimizer put behind a product or a convolution, as one node with it.</summary>
    private void Then(string y, string[] operations, int input, int[]? shape, int type)
    {
        for (int i = 0; i < operations.Length; i++)
        {
            string? to = i == operations.Length - 1 ? Out(shape, type) : null;
            switch (operations[i])
            {
                case "BiasAdd": { string bias = In(input++); if (!Last && shape is { Length: > 2 }) bias = Reshape(bias, L(-1).Concat(Enumerable.Repeat(1L, shape.Length - 2)).ToArray()); y = Do("Add", new[] { y, bias }, to); break; }
                case "Relu" or "Elu" or "Tanh" or "Sigmoid": y = Do(operations[i], new[] { y }, to); break;
                case "Relu6": y = Do("Clip", new[] { y }, to, ("min", 0.0), ("max", 6.0)); break;
                case "LeakyRelu": y = Do("LeakyRelu", new[] { y }, to, ("alpha", Real("leakyrelu_alpha", 0.2f))); break;
                case "FusedBatchNorm": y = Normalised(y, Last, shape?.Length ?? 4, input, input + 1, input + 2, input + 3, Real("epsilon", 1e-4f), to); input += 4; break;
                default: throw No($"{operations[i]} in one node with it");
            }
        }
    }

    private void CrossEntropy(bool sparse)
    {
        var x = Sides(0); int[]? rows = x is { Length: 2 } ? new[] { x[0] } : new[] { -1 }; string log = Do("LogSoftmax", new[] { In(0) }, null, ("axis", -1L));
        if (Wanted(0) || !Wanted(1))
            if (sparse) Do("Neg", new[] { Do("Squeeze", new[] { Do("GatherElements", new[] { log, Do("Unsqueeze", new[] { In(1), Ints(1) }) }, null, ("axis", 1L)), Ints(1) }) }, Out(rows)); else Do("Neg", new[] { Do("ReduceSum", new[] { Do("Mul", new[] { In(1), log }), Ints(-1) }, null, ("keepdims", 0L)) }, Out(rows));
        if (!Wanted(1)) return; string soft = Do("Softmax", new[] { In(0) }, null, ("axis", -1L)), right = !sparse ? In(1) : Cast(Do("Equal", new[] { Do("Unsqueeze", new[] { In(1), Ints(1) }), Count(Side(0, 1), L(1, -1), OnnxOf(Kind(1))) }), OnnxDataType.FLOAT); Do("Sub", new[] { soft, right }, Out(x, 0, 1));
    }

    private void Pad()
    {
        int[]? x = Sides(0); var known = Partly(1); int? rank = x?.Length ?? (known?.Length / 2) ?? (Sides(1) is { Length: 2 } p && p[0] >= 0 ? p[0] : null); int[]? shape = Unknown(rank); if (known != null && known.Length != 2 * rank) throw Wrong($"has {known.Length} paddings for {rank} dimensions");
        if (x != null && known != null) shape = x.Select((d, i) => d < 0 || float.IsNaN(known[2 * i] + known[2 * i + 1]) ? -1 : checked(d + (int)known[2 * i] + (int)known[2 * i + 1])).ToArray();
        string amounts = Few(1) is { } v ? Ints(Enumerable.Range(0, v.Length).Select(i => v[i % (v.Length / 2) * 2 + i / (v.Length / 2)]).ToArray()) : Reshape(Turn(In(1), L(1, 0)), L(-1));       // [before, after] of each dimension; ONNX has all befores first
        Do("Pad", _node.Op == "PadV2" ? new[] { In(0), amounts, In(2) } : new[] { In(0), amounts }, Out(shape), ("mode", _node.Op != "MirrorPad" ? "constant" : _node.GetAttrString("mode", "REFLECT") == "SYMMETRIC" ? "symmetric" : "reflect"));
    }

    private void StridedSlice()
    {
        var x = Sides(0); int? rank = x?.Length; long startAll = Int("begin_mask"), endAll = Int("end_mask"), ellipsis = Int("ellipsis_mask"), added = Int("new_axis_mask"), dropped = Int("shrink_axis_mask"); var by = Few(3, "steps"); var from = Few(1); var to = Few(2); int n = by.Length;
        if (from != null && from.Length != n || to != null && to.Length != n) throw Wrong("has not as many places as steps"); if (ellipsis != 0 && (ellipsis & (ellipsis - 1)) != 0) throw Wrong("has more than one ellipsis");
        // an axis behind an ellipsis is counted from the end, and so is its place in the result; those that stay as they are need no entry
        int middle = Enumerable.Range(0, n).FirstOrDefault(i => (ellipsis >> i & 1) != 0, n), behind = Enumerable.Range(middle + 1, Math.Max(0, n - middle - 1)).Count(i => (added >> i & 1) == 0), stays = Enumerable.Range(middle + 1, Math.Max(0, n - middle - 1)).Count(i => (added >> i & 1) != 0 || (dropped >> i & 1) == 0);
        if (rank is { } r && Enumerable.Range(0, n).Count(i => i != middle && (added >> i & 1) == 0) > r) throw Wrong("cuts more dimensions than there are");
        var cuts = new List<(int Spec, int Axis, bool One)>(); var insert = new List<long>(); int axis = 0, place = 0; var length = new Dictionary<int, int>();
        for (int i = 0; i < n; i++)
        {
            if (i == middle) { axis = -behind; place = -stays; continue; }
            if ((added >> i & 1) != 0) { insert.Add(place++); continue; }
            bool one = (dropped >> i & 1) != 0; if (by[i] == 0) throw Wrong("has a step of 0"); cuts.Add((i, axis, one));
            if (rank is { } q) { int a = axis < 0 ? axis + q : axis, side = x![a]; length[a] = one ? 0 : side < 0 || from == null && (startAll >> i & 1) == 0 || to == null && (endAll >> i & 1) == 0 ? -1 : Length(side, i); }
            axis++; if (!one) place++;
        }
        int Length(int side, int i)
        {
            long step = by[i], low = step > 0 ? 0 : -1, high = step > 0 ? side : side - 1; long Place(long v) => Math.Clamp(v < 0 ? v + side : v, low, high);
            long a = (startAll >> i & 1) != 0 ? step > 0 ? 0 : side - 1 : Place(from![i]), b = (endAll >> i & 1) != 0 ? step > 0 ? side : -1 : Place(to![i]); return (int)Math.Max(0, step > 0 ? (b - a + step - 1) / step : (a - b - step - 1) / -step);
        }
        int[]? shape = null;
        if (rank is { } all)
        {
            var left = Enumerable.Range(0, all).Where(a => !cuts.Any(c => c.One && (c.Axis < 0 ? c.Axis + all : c.Axis) == a)).Select(a => length.GetValueOrDefault(a, x![a])).ToList(); int final = left.Count + insert.Count;
            foreach (int at in insert.Select(a => (int)(a < 0 ? a + final : a)).Order()) left.Insert(at, 1); shape = left.ToArray();
        }

        bool reshape = insert.Count > 0 || cuts.Any(c => c.One); string output = Out(shape), y = In(0); var axes = cuts.Select(c => (long)c.Axis).ToArray(); string? first = reshape ? null : output;
        bool everything = cuts.All(c => !c.One && by[c.Spec] == 1 && ((startAll >> c.Spec & 1) != 0 || from != null && from[c.Spec] == 0) && (endAll >> c.Spec & 1) != 0);
        if (everything) { if (!reshape) Do("Identity", new[] { y }, output); }
        else if (from != null && to != null)
            y = Slice(y, cuts.Select(c => c.One || (startAll >> c.Spec & 1) == 0 ? from[c.Spec] : by[c.Spec] > 0 ? 0 : End).ToArray(), cuts.Select(c => c.One ? from[c.Spec] == -1 ? End : from[c.Spec] + 1 : (endAll >> c.Spec & 1) == 0 ? to[c.Spec] : by[c.Spec] > 0 ? End : (long)-End).ToArray(),
                axes, cuts.All(c => c.One || by[c.Spec] == 1) ? null : cuts.Select(c => c.One ? 1 : by[c.Spec]).ToArray(), first);
        else
        {
            int type = OnnxOf(Kind(1)), m = cuts.Count; var specs = Ints(cuts.Select(c => (long)c.Spec).ToArray()); string Chosen(int k) => m == n ? In(k) : Do("Gather", new[] { In(k), specs }, null, ("axis", 0L));
            string Mask(Func<(int Spec, int Axis, bool One), bool> bit) => Constant(new[] { m }, cuts.Select(c => bit(c) ? 1f : 0f).ToArray(), OnnxDataType.BOOL); string Each(Func<(int Spec, int Axis, bool One), long> value) => Constant(new[] { m }, cuts.Select(c => (float)value(c)).ToArray(), type);
            string start = Do("Where", new[] { Mask(c => !c.One && (startAll >> c.Spec & 1) != 0), Each(c => by[c.Spec] > 0 ? 0 : End), Chosen(1) }), next = Do("Where", new[] { Do("Equal", new[] { start, Number(-1, type) }), Number(End, type), Do("Add", new[] { start, Number(1, type) }) });
            string stop = Do("Where", new[] { Mask(c => c.One), next, Do("Where", new[] { Mask(c => (endAll >> c.Spec & 1) != 0), Each(c => by[c.Spec] > 0 ? End : -End), Chosen(2) }) });
            y = Do("Slice", new[] { y, start, stop, Ints(axes), Ints(cuts.Select(c => c.One ? 1 : by[c.Spec]).ToArray()) }, first);
        }
        var drop = cuts.Where(c => c.One).Select(c => (long)c.Axis).ToArray(); if (drop.Length > 0) y = Do("Squeeze", new[] { y, Ints(drop) }, insert.Count > 0 ? null : output); if (insert.Count > 0) Do("Unsqueeze", new[] { y, Ints(insert.ToArray()) }, output);
    }

    private void Take(long axis, long batch)
    {
        int[]? x = Sides(0), at = Sides(1); string data = In(0), places = In(1); if (batch < 0) batch += Rank(1);
        if (batch == 0)
        {
            int[]? shape = x == null || at == null ? null : x.Take(Axis(axis, x.Length)).Concat(at).Concat(x.Skip(Axis(axis, x.Length) + 1)).ToArray(); string y = Out(shape); long behind = axis < 0 ? axis : axis + 1;
            // one place: whether it keeps a dimension of its own depends on how it is written, which its value does not show
            if (at is { Length: 0 }) { if (Few(1) is { } one) Do("Squeeze", new[] { Slice(data, L(one[0]), L(one[0] == -1 ? End : one[0] + 1), L(axis)), Ints(axis) }, y); else Do("Squeeze", new[] { Do("Gather", new[] { data, Reshape(places, L(1, 1)) }, null, ("axis", axis)), Ints(behind - 1, behind) }, y); }
            else if (at == null) throw No("places of which the file does not say how many dimensions they have"); else if (at.Length == 1 && at[0] is < 0 or 1) Do("Squeeze", new[] { Do("Gather", new[] { data, Do("Unsqueeze", new[] { places, Ints(1) }) }, null, ("axis", axis)), Ints(behind) }, y);
            else Do("Gather", new[] { data, places }, y, ("axis", axis)); return;
        }
        int rank = Rank(0), many = Rank(1), a = Axis(axis, rank), b = (int)batch; if (b > a || b > many) throw Wrong("has more batch dimensions than there are"); int between = a - b, chosen = many - b, total = rank - 1 + chosen;
        string to = Out(x!.Take(a).Concat(at!.Skip(b)).Concat(x!.Skip(a + 1)).ToArray()); if (between > 0) data = Turn(data, Enumerable.Range(0, b).Append(a).Concat(Enumerable.Range(b, rank - b).Where(d => d != a)).Select(d => (long)d).ToArray());
        string picked = Do("GatherND", new[] { data, Do("Unsqueeze", new[] { places, Ints(-1) }) }, between > 0 ? null : to, ("batch_dims", (long)b));       // batch, places, the dimensions before the axis, those behind it -> batch, before, places, behind
        if (between > 0) Turn(picked, Enumerable.Range(0, b).Concat(Enumerable.Range(b + chosen, between)).Concat(Enumerable.Range(b, chosen)).Concat(Enumerable.Range(b + chosen + between, total - b - chosen - between)).Select(d => (long)d).ToArray(), to);
    }

    /// <summary>A place outside the range has the off value everywhere: ONNX's OneHot counts negative ones from the end.</summary>
    private void OneHot()
    {
        long axis = Int("axis", -1); var x = Sides(0); int type = OnnxOf(Kind(0)); int depth = Partly(1) is { Length: 1 } n && !float.IsNaN(n[0]) ? (int)n[0] : -1; int behind = axis < 0 ? 0 : Rank(0) - Axis(axis, Rank(0) + 1);
        string y = Out(x == null ? null : axis < 0 ? x.Append(depth).ToArray() : x.Take((int)axis).Append(depth).Concat(x.Skip((int)axis)).ToArray(), Kind(2)), all = Count(depth >= 0 ? (long)depth : Reshape(Cast(In(1), OnnxDataType.INT64), L(1)), L(-1).Concat(Enumerable.Repeat(1L, behind)).ToArray(), type);
        Do("Where", new[] { Do("Equal", new[] { Do("Unsqueeze", new[] { In(0), Ints(axis) }), all }), In(2), In(3) }, y);
    }

    /// <summary>Rows with the same number are taken together; of the sparse ones a list says first which rows. A number without a row gives 0, or what the reduction begins with where the operator says so.</summary>
    private void Segments()
    {
        string op = _node.Op; bool open = op.StartsWith("Unsorted"), sparse = op.StartsWith("Sparse"), counted = open || op.EndsWith("NumSegments"); int ids = sparse ? 2 : 1, type = OnnxOf(Kind(0)), idType = OnnxOf(Kind(ids)), rank = open ? Rank(1) : 1; bool whole = Whole(0); var x = Sides(0); string data = In(0), at = In(ids);
        if (sparse) data = Do("Gather", new[] { data, Do("Unsqueeze", new[] { In(1), Ints(1) }) }, null, ("axis", 0L)); if (sparse) data = Do("Squeeze", new[] { data, Ints(1) });
        string how = op.Contains("Prod") ? "mul" : op.Contains("Max") ? "max" : op.Contains("Min") ? "min" : "add"; double start = how switch { "mul" => 1, "max" => whole ? int.MinValue : float.MinValue, "min" => whole ? int.MaxValue : float.MaxValue, _ => 0 };
        object rows = counted ? Few(sparse ? 3 : 2) is { Length: 1 } n ? n[0] : Reshape(Cast(In(sparse ? 3 : 2), OnnxDataType.INT64), L(1)) : Fixed(ids) is { Length: > 0 } f ? (long)f.Max() + 1 : Plus(Reshape(Cast(Do("ReduceMax", new[] { at }, null, ("keepdims", 0L)), OnnxDataType.INT64), L(1)), 1);
        string y = Out(x == null ? null : x.Skip(rank).Prepend(Known(rows)).ToArray()), more = Text(Plus(rows, 1)), places = Do("Unsqueeze", new[] { open ? Do("Where", new[] { Do("Less", new[] { at, Number(0, idType) }), Reshape(Cast(Text(rows), idType), L()), at }) : at, Ints(-1) });       // a negative number: into a row behind the last, which is cut off again
        string shape = x != null && x.Skip(rank).All(d => d >= 0) ? Sizes(x.Skip(rank).Select(d => (object)(long)d).Prepend(more).ToArray()) : Do("Concat", new[] { more, Slice(Do("Shape", new[] { data }), L(rank), L(End), L(0)) }, null, ("axis", 0L));
        string Total(string values, string size, double first, string reduction, int of, string? to = null) => Upto(Do("ScatterND", new[] { Do("Expand", new[] { Number(first, of), size }), places, values }, null, ("reduction", reduction)), L(0), Text(rows), to);
        string Upto(string v, long[] low, string high, string? to) => Do("Slice", new[] { v, Ints(low), high, Ints(0) }, to);
        bool mean = op.Contains("Mean"), root = op.Contains("SqrtN"), empty = !open && how is "max" or "min"; if (!mean && !root && !empty) { Total(data, shape, start, how, type, y); return; }
        // how many rows each number has, in a shape that spreads over the others
        string ones = Do("Expand", new[] { Number(1), Do("Shape", new[] { at }) }), many = Total(ones, more, 0, "add", OnnxDataType.FLOAT); if (x is not { Length: 1 }) many = x != null ? Reshape(many, L(-1).Concat(Enumerable.Repeat(1L, x.Length - 1)).ToArray()) : throw No("rows of which the file does not say how many dimensions they have");
        string all = Total(data, shape, start, how, type); if (empty) { Do("Where", new[] { Do("Greater", new[] { many, Number(0) }), all, Number(0, type) }, y); return; }
        string by = Do("Max", new[] { many, Number(1) }); if (root) by = Do("Sqrt", new[] { by }); Do("Div", new[] { all, whole ? Cast(by, type) : by }, y);
    }

    private void Stitch()
    {
        int n = _in.Length / 2, type = OnnxOf(Kind(0)); if (n < 1 || _in.Length != 2 * n) throw Wrong("has not as many places as values"); int rank = Rank(0); var x = Sides(n); int[]? rest = x?.Skip(rank).ToArray(); if (rest == null || rest.Any(d => d < 0)) throw No("values of which the file does not say the shape");
        string at = Do("Concat", Enumerable.Range(0, n).Select(k => Reshape(In(k), L(-1))).ToArray(), null, ("axis", 0L)), data = Do("Concat", Enumerable.Range(n, n).Select(k => Reshape(In(k), L(rest).Prepend(-1).ToArray())).ToArray(), null, ("axis", 0L));
        bool known = Enumerable.Range(0, n).All(k => Fixed(k) != null); object rows = known ? (long)Enumerable.Range(0, n).SelectMany(k => Fixed(k)!).DefaultIfEmpty(-1).Max() + 1 : Plus(Reshape(Cast(Do("ReduceMax", new[] { at }, null, ("keepdims", 0L)), OnnxDataType.INT64), L(1)), 1); int of = Kind(n);
        Do("ScatterND", new[] { Do("Expand", new[] { Number(0, OnnxOf(of)), Sizes(rest.Select(d => (object)(long)d).Prepend(rows).ToArray()) }), Do("Unsqueeze", new[] { at, Ints(1) }), data }, Out(rest.Prepend(Known(rows)).ToArray(), of));
    }

    private void Best()
    {
        bool nth = _node.Op == "NthElement", most = !nth || Flag("reverse"); long? n = _node.Op == "TopK" ? Int("k") : Few(1) is { Length: 1 } k ? k[0] : null; if (nth && n == null) throw No("a place that only the run knows"); if (nth) n++; string count = n is { } c ? Ints(c) : Reshape(Cast(In(1), OnnxDataType.INT64), L(1)); var x = Sides(0);
        var a = new (string, object)[] { ("axis", -1L), ("largest", most ? 1L : 0L), ("sorted", 1L) }; if (nth) { string values = Temporary(); Add("TopK", new[] { In(0), count }, new[] { values, Temporary() }, a); Do("Squeeze", new[] { Slice(values, L(-1), L(End), L(-1)), Ints(-1) }, Out(x?[..^1])); return; }
        int[]? shape = x == null ? null : With(x, x.Length - 1, n is { } m ? (int)m : -1); Add("TopK", new[] { In(0), count }, new[] { Out(shape), Out(shape, _node.GetAttrType("index_type", Int32), 1) }, a);
    }

    /// <summary>Whether the right class is among the k best: fewer than k are better. A class outside the range, or predictions that are no numbers, are not.</summary>
    private void InBest()
    {
        string k = _node.Op == "InTopK" ? Number(Int("k"), OnnxDataType.INT32) : Cast(In(2), OnnxDataType.INT32), own = Do("GatherElements", new[] { In(0), Do("Unsqueeze", new[] { In(1), Ints(1) }) }, null, ("axis", 1L));
        string better = Do("ReduceSum", new[] { Cast(Do("Greater", new[] { In(0), own }), OnnxDataType.INT32), Ints(1) }, null, ("keepdims", 0L)), numbers = Do("Not", new[] { Do("Or", new[] { Do("IsNaN", new[] { Do("Squeeze", new[] { own, Ints(1) }) }), Do("IsInf", new[] { Do("Squeeze", new[] { own, Ints(1) }) }) }) });
        Do("And", new[] { Do("Less", new[] { better, k }), numbers }, Out(Sides(1), Bool));
    }

    private void Bins()
    {
        bool dense = _node.Op == "DenseBincount", once = dense && Flag("binary_output"); int type = Kind(2), onnx = OnnxOf(type); long size = Few(1, "a number of bins")[0]; if (size < 0) throw Wrong($"has {size} bins"); var x = Sides(0); int rank = dense ? Rank(0) : 1; string flat = dense && rank == 2 ? In(0) : Reshape(In(0), L(-1));
        if (rank > 2) throw Wrong("counts in more than two dimensions"); bool weighted = !once && (Sides(2) is { } w ? !w.Contains(0) : throw No("weights of which the file does not say the shape")); int own = OnnxOf(Kind(0));
        // a table [.., values, bins] of which value is which bin, summed up over the values
        string hit = Do("Equal", new[] { Do("Unsqueeze", new[] { flat, Ints(-1) }), Count(size, L(-1), own) }), y = Out(rank == 2 ? new[] { x?[0] ?? -1, (int)size } : new[] { (int)size }, type); if (once) { Cast(Do("ReduceMax", new[] { hit, Ints(-2) }, null, ("keepdims", 0L)), onnx, y); return; }
        string each = Cast(hit, onnx); if (weighted) each = Do("Mul", new[] { each, Do("Unsqueeze", new[] { dense && rank == 2 ? In(2) : Reshape(In(2), L(-1)), Ints(-1) }) }); Do("ReduceSum", new[] { each, Ints(-2) }, y, ("keepdims", 0L));
    }

    /// <summary>How many of the limits a value has reached, or passed.</summary>
    private void Buckets(string x, bool whole, string limits, bool reached, string output)
    {
        string passed = Do(reached ? "GreaterOrEqual" : "Greater", new[] { Do("Unsqueeze", new[] { whole ? Cast(x, OnnxDataType.FLOAT) : x, Ints(-1) }), limits }); Do("ReduceSum", new[] { Cast(passed, OnnxDataType.INT32), Ints(-1) }, output, ("keepdims", 0L));
    }

    private void Random()
    {
        string op = _node.Op; bool stateless = op.StartsWith("Stateless"); long low = Int("seed"), high = Int("seed2"); if (stateless && Fixed(1) is { Length: 2 } s) (low, high) = ((long)s[0], (long)s[1]); var seed = low != 0 || high != 0 ? new (string, object)[] { ("seed", (double)(low * 31 + high)) } : Array.Empty<(string, object)>();
        if (op == "Multinomial") { long n = Few(1, "a number of samples")[0]; int of = _node.GetAttrType("output_dtype", Int64); Do("Multinomial", new[] { In(0) }, Out(new[] { Sides(0)?[0] ?? -1, (int)n }, of), seed.Append(("sample_size", n)).Append(("dtype", (long)OnnxOf(of))).ToArray()); return; }
        string Drawn(string kind, string shape, long[]? fixedShape, string? to = null) => fixedShape != null ? Do(kind, Array.Empty<string>(), to, seed.Append(("shape", fixedShape)).ToArray()) : Do(kind + "Like", new[] { Do("Expand", new[] { Number(0), shape }) }, to, seed);
        if (op == "RandomShuffle") { object rows = Side(0, 0); string order = Temporary(), keys = Drawn("RandomUniform", Text(rows), rows is long r ? L(r) : null); Add("TopK", new[] { keys, Text(rows) }, new[] { Temporary(), order }, ("axis", 0L)); Do("Squeeze", new[] { Do("Gather", new[] { In(0), Do("Unsqueeze", new[] { order, Ints(1) }) }, null, ("axis", 0L)), Ints(1) }, Out(Sides(0))); return; }
        int type = op.Contains("Int") ? Kind(stateless ? _in.Length - 2 : 1) : _node.GetAttrType("dtype", Float); var shape = Few(0); string y = Out(Partly(0) is { } f ? Resolved(f, null) : null, type);
        if (op.Contains("Int")) { int k = stateless ? _in.Length - 2 : 1, whole = OnnxOf(type); string wide = Cast(Do("Sub", new[] { In(k + 1), In(k) }), OnnxDataType.FLOAT); Do("Add", new[] { Cast(Do("Floor", new[] { Do("Mul", new[] { Drawn("RandomUniform", In(0), shape), wide }) }), whole), In(k) }, y); return; }
        if (op == "TruncatedNormal") throw No("a cut-off normal distribution"); Drawn(op.Contains("Normal") ? "RandomNormal" : "RandomUniform", In(0), shape, y);
    }
}
