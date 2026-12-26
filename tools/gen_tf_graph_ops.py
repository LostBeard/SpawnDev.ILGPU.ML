"""gen_tf_graph_ops.py OUT.json : one small TensorFlow graph (GraphDef) per operator and option, with the inputs and what TensorFlow gives for them. For MLTestBase.TFGraphOpsTests.

The graphs are written with tf.raw_ops and saved as they are, not optimized. A side of an input can be open, as in real files; those graphs run a second time with other sizes.
Needs: pip install tensorflow-cpu (runs on GitHub's Linux machines in about two minutes).
"""
import base64, json, os, sys
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'      # on by default only on some processors, and without it a depthwise convolution with dilations does not run
import numpy as np, tensorflow as tf

R, v1 = tf.raw_ops, tf.compat.v1; rng = np.random.default_rng(7); cases = []; left = []
def f(*shape, lo=-3.0, hi=3.0): return (rng.random(shape) * (hi - lo) + lo).astype(np.float32)
def i(*shape, lo=-9, hi=10, t=np.int32): return rng.integers(lo, hi, shape).astype(t)
def flat(a):
    a = np.asarray(a); a = np.stack([a.real, a.imag], -1) if np.iscomplexobj(a) else a; return dict(shape=list(a.shape), type=str(a.dtype), values=[float(v) if np.isfinite(v) else "NaN" if np.isnan(v) else "Infinity" if v > 0 else "-Infinity" for v in a.astype(np.float64).ravel()])


def add(name, build, inputs, open=None, more=(), within=0, change=None, options=None, named=False):
    """build: placeholders -> output or outputs. open: for each input the sides that the file leaves open (True: all, None: nothing at all is said). more: other inputs for the same graph. change: a function that rewrites the GraphDef after the values
    are known. options: the shapes the caller gives, by input. named: the caller says which outputs it wants, because the graph has other values that nobody reads."""
    try:
        with tf.Graph().as_default() as g:
            asked = []
            for k, x in enumerate(inputs):
                x = np.asarray(x); o = () if open is None else open[k] if k < len(open) else (); shape = None if o is None else [None if o is True or d in o else s for d, s in enumerate(x.shape)]; asked.append(v1.placeholder(x.dtype, shape, name=f"in{k}"))
            y = build(*asked); y = list(y) if isinstance(y, (list, tuple)) else [y]; out = [R.Identity(input=v, name=f"out{k}") for k, v in enumerate(y)]
            with v1.Session() as s: runs = [(xs, s.run(out, {p: x for p, x in zip(asked, xs)})) for xs in [inputs, *more]]
            d = g.as_graph_def();
            if change: change(d)
        for _, ys in runs:
            for v in ys: assert np.isfinite(np.asarray(v, np.float64)).all(), "NOT FINITE"
        ops = sorted({n.op for part in [d.node, *[fn.node_def for fn in d.library.function]] for n in part} - {"Placeholder", "Const", "Identity"})
        c = dict(name=name, ops=ops, model=base64.b64encode(d.SerializeToString(deterministic=True)).decode(), inputs=[flat(x) for x in inputs], outputs=[flat(v) for v in runs[0][1]])
        if within: c["within"] = within
        if len(runs) > 1: c["more"] = [dict(inputs=[flat(x) for x in xs], outputs=[flat(v) for v in ys]) for xs, ys in runs[1:]]
        if named or change: c["named"] = [f"out{k}" for k in range(len(out))]
        if options: c["shapes"] = {f"in{k}": v for k, v in options.items()}
        cases.append(c)
    except Exception as e: left.append(name); print("LEFT OUT", name, type(e).__name__, str(e).replace("\n", " ")[:260])


def batch(name, build, x, *rest, within=0, sides=(0,), other=None):          # the first input with an open batch, and a second run with another one
    more = other if other is not None else np.concatenate([x[:1] * .5, x, x[-1:] * -1 if x.dtype.kind == "f" else x[-1:]]).astype(x.dtype)
    add(name, build, [x, *rest], open=[sides], more=[[more, *rest]], within=within)


# ── element by element ──
for n in "Abs Neg Exp Sin Cos Tan Atan Sinh Cosh Asinh Tanh Sigmoid Erf Floor Ceil Sign Relu Softplus Expm1 Round Rint Square Relu6 Elu Selu".split():
    p = "features" if n in ("Relu", "Softplus", "Relu6", "Elu", "Selu") else "x"; add(n, lambda x, n=n, p=p: getattr(R, n)(**{p: x}), [f(2, 3, 5)])
for n, lo, hi in (("Log", .01, 9), ("Sqrt", 0, 9), ("Rsqrt", .1, 9), ("Asin", -1, 1), ("Acos", -1, 1), ("Acosh", 1, 9), ("Atanh", -.9, .9), ("Log1p", -.9, 5), ("Reciprocal", .2, 5), ("Inv", .2, 5)): add(n, lambda x, n=n: getattr(R, n)(x=x), [f(3, 7, lo=lo, hi=hi)], **({"within": 1e-4} if n in ("Asin", "Acos") else {}))      # WebGL's own asin and acos are off by up to 7e-5
add("Round, halves", lambda x: [R.Round(x=x), R.Rint(x=x)], [np.float32([-2.5, -1.5, -.5, .5, 1.5, 2.5, 3.5])]); add("Abs and Neg of whole numbers", lambda x: [R.Abs(x=x), R.Neg(x=x), R.Sign(x=x), R.Square(x=x)], [i(4, 3)])
add("Softsign", lambda x: R.Softsign(features=x), [f(9)]); add("LeakyRelu", lambda x: [R.LeakyRelu(features=x), R.LeakyRelu(features=x, alpha=.01)], [f(2, 9)])
odd = np.float32([1, np.nan, np.inf, -np.inf, 0, -5]); add("IsNan IsInf IsFinite", lambda x: [R.IsNan(x=x), R.IsInf(x=x), R.IsFinite(x=x)], [odd])
add("LogicalNot And Or", lambda a, b: [R.LogicalNot(x=a), R.LogicalAnd(x=a, y=b), R.LogicalOr(x=a, y=b)], [i(3, 4, lo=0, hi=2).astype(bool), i(4, lo=0, hi=2).astype(bool)])
add("bits", lambda a, b: [R.Invert(x=a), R.BitwiseAnd(x=a, y=b), R.BitwiseOr(x=a, y=b), R.BitwiseXor(x=a, y=b)], [i(7, lo=0, hi=200), i(7, lo=0, hi=200)]); add("shifts", lambda a, b: [R.LeftShift(x=a, y=b), R.RightShift(x=a, y=b)], [i(7, lo=-90, hi=90), i(7, lo=0, hi=5)])
for a, b in (("float32", "int32"), ("int32", "float32"), ("float32", "bool"), ("bool", "float32"), ("int64", "int32"), ("float32", "float16"), ("int32", "uint8"), ("float32", "int8")):
    add(f"Cast {a} {b}", lambda x, b=b: R.Cast(x=x, DstT=b), [(f(9, lo=0 if b == "uint8" else -9, hi=9) if a == "float32" else i(9, lo=0, hi=2 if a == "bool" else 200)).astype(a)], within=.01 if b == "float16" else 0)
add("Bitcast", lambda x: R.Bitcast(input=x, type="int32"), [np.float32([0, 1, -1, 2])]); batch("ZerosLike OnesLike", lambda x: [R.ZerosLike(x=x), R.OnesLike(x=x)], f(2, 3))
for n in "Add AddV2 Sub Mul RealDiv Maximum Minimum SquaredDifference".split():
    add(n, lambda a, b, n=n: getattr(R, n)(x=a, y=b), [f(2, 3, 4), f(3, 1, lo=.5, hi=3)])
    if n != "RealDiv": add(n + " of whole numbers", lambda a, b, n=n: getattr(R, n)(x=a, y=b), [i(2, 3), i(3)])
add("Pow", lambda a, b: R.Pow(x=a, y=b), [f(3, 4, lo=.1), f(4)]); add("Pow, a constant", lambda a: [R.Pow(x=a, y=2.), R.Pow(x=a, y=.5)], [f(3, 4, lo=.1)])
for n in ("Div", "TruncateDiv", "FloorDiv", "FloorMod", "TruncateMod", "Mod"): add(n + " of whole numbers", lambda a, b, n=n: getattr(R, n)(x=a, y=b), [i(3, 6, lo=-50, hi=50), np.int32([1, -2, 3, -4, 7, 5])])
for n in ("Div", "FloorDiv", "FloorMod", "Mod"): add(n, lambda a, b, n=n: getattr(R, n)(x=a, y=b), [f(3, 6, lo=-9, hi=9), np.float32([1, -2, 1.5, -4.25, .75, 5])], within=2e-5)
for n in ("DivNoNan", "MulNoNan"): add(n, lambda a, b, n=n: getattr(R, n)(x=a, y=b), [f(2, 4), np.float32([0, 1, -2, 0])])
for n in ("Xdivy", "Xlogy", "Xlog1py"): add(n, lambda a, b, n=n: getattr(R, n)(x=a, y=b), [np.float32([0, 1, -2, 3]), np.float32([0, 1, 2, .5])])
add("MulNoNan, infinity", lambda a, b: R.MulNoNan(x=R.Div(x=a, y=0. * a), y=b), [f(3), np.float32([0, 0, 0])]); add("Atan2", lambda a, b: R.Atan2(y=a, x=b), [np.float32([1, 1, -1, -1, 0, 0, 2, -2, 0]), np.float32([1, -1, 1, -1, 1, -1, 0, 0, 0])])
for n in "Equal NotEqual Less LessEqual Greater GreaterEqual".split(): add(n, lambda a, b, n=n: getattr(R, n)(x=a, y=b), [i(3, 5, lo=0, hi=3).astype(np.float32), i(5, lo=0, hi=3).astype(np.float32)])
add("ApproximateEqual", lambda a, b: R.ApproximateEqual(x=a, y=b, tolerance=.5), [f(9), f(9)]); add("AddN", lambda a, b, c: [R.AddN(inputs=[a, b, c]), R.AddN(inputs=[a])], [f(2, 3), f(2, 3), f(2, 3)]); add("ClipByValue", lambda x: R.ClipByValue(t=x, clip_value_min=-1., clip_value_max=.5), [f(3, 5)])
yes = i(3, lo=0, hi=2).astype(bool); add("Select", lambda c, a, b: R.Select(condition=c, x=a, y=b), [yes, f(3, 4), f(3, 4)]); add("Select, a condition for all", lambda c, a, b: R.Select(condition=c, x=a, y=b), [i(3, 4, lo=0, hi=2).astype(bool), f(3, 4), f(3, 4)])
add("Select, one condition", lambda c, a, b: R.Select(condition=c, x=a, y=b), [np.bool_(False), f(3, 4), f(3, 4)]); add("SelectV2", lambda c, a, b: R.SelectV2(condition=c, t=a, e=b), [yes, f(4, 3), f(1, 3)])
add("passed on", lambda a, b: [R.StopGradient(input=a), *R.IdentityN(input=[a, b]), R.CheckNumerics(tensor=a, message=""), R.PreventGradient(input=b), R.EnsureShape(input=a, shape=[None, 3]), R.PlaceholderWithDefault(input=b, shape=[2])], [f(2, 3), f(2)])

# ── over some axes ──
for n in "Mean Sum Prod Max Min EuclideanNorm".split():
    for ax, keep in ((1, False), ([0, -1], True), ([], False), ([0, 1, 2], False)): add(f"{n} over {ax}", lambda x, n=n, ax=ax, keep=keep: getattr(R, n)(input=x, axis=np.int32(ax), keep_dims=keep), [f(2, 3, 4)])
add("sums of whole numbers", lambda x: [R.Mean(input=x, axis=[1]), R.Sum(input=x, axis=[0]), R.Max(input=x, axis=[1]), R.Prod(input=x, axis=[0]), R.Mean(input=x, axis=[0, 1])], [i(3, 4)]); add("Any All", lambda x: [R.Any(input=x, axis=[1]), R.All(input=x, axis=[0]), R.Any(input=x, axis=[0, 1], keep_dims=True)], [i(3, 4, lo=0, hi=2).astype(bool)])
batch("Mean over an open side", lambda x: [R.Mean(input=x, axis=[0]), R.Mean(input=x, axis=[0, 1])], f(2, 3)); batch("Mean of whole numbers over an open side", lambda x: R.Mean(input=x, axis=[0]), i(2, 3)); add("Sum, axes from the run", lambda x, a: R.Sum(input=x, axis=a, keep_dims=True), [f(2, 3, 4), np.int32([1])])
add("Mean over everything", lambda x: tf.reduce_mean(x), [f(2, 3)], open=[True], more=[[f(4, 5)]])
for n in ("ArgMax", "ArgMin"): add(n, lambda x, n=n: [getattr(R, n)(input=x, dimension=1), getattr(R, n)(input=x, dimension=-1, output_type="int32")], [f(2, 3, 4)])
for kw in (dict(), dict(exclusive=True), dict(reverse=True), dict(exclusive=True, reverse=True)): add(f"Cumsum {kw}", lambda x, kw=kw: [R.Cumsum(x=x, axis=1, **kw), R.Cumprod(x=x, axis=-1, **kw), R.CumulativeLogsumexp(x=x, axis=1, **{k: v for k, v in kw.items() if k == "reverse"})], [f(2, 5)])
add("L2Loss", lambda x: R.L2Loss(t=x), [f(3, 4)]); batch("Softmax LogSoftmax", lambda x: [R.Softmax(logits=x), R.LogSoftmax(logits=x)], f(3, 5))
add("SoftmaxCrossEntropyWithLogits", lambda x, y: list(R.SoftmaxCrossEntropyWithLogits(features=x, labels=y)), [f(3, 5), f(3, 5, lo=0, hi=1)]); batch("SparseSoftmaxCrossEntropyWithLogits", lambda x: list(R.SparseSoftmaxCrossEntropyWithLogits(features=x, labels=R.ArgMax(input=x * -1., dimension=1))), f(3, 5))

# ── matrices ──
for a in (False, True):
    for b in (False, True): add(f"MatMul {a} {b}", lambda x, a=a, b=b: R.MatMul(a=x, b=f(4, 5) if not b else f(5, 4), transpose_a=a, transpose_b=b), [f(3, 4) if not a else f(4, 3)]); add(f"BatchMatMulV2 {a} {b}", lambda x, y, a=a, b=b: R.BatchMatMulV2(x=x, y=y, adj_x=a, adj_y=b), [f(2, 1, *((4, 3) if a else (3, 4))), f(3, *((5, 4) if b else (4, 5)))])
batch("MatMul with a bias", lambda x: R.Relu(features=R.BiasAdd(value=R.MatMul(a=x, b=f(4, 5)), bias=f(5))), f(3, 4)); add("BatchMatMul", lambda x, y: R.BatchMatMul(x=x, y=y), [f(2, 3, 4), f(2, 4, 2)]); add("Einsum", lambda x, y: R.Einsum(inputs=[x, y], equation="bij,bkj->bik"), [f(2, 3, 4), f(2, 5, 4)])
add("Cross", lambda a, b: R.Cross(a=a, b=b), [f(4, 3), f(4, 3)]); add("MatrixInverse", lambda x: R.MatrixInverse(input=x), [f(2, 3, 3) + 4 * np.eye(3, dtype=np.float32)], within=2e-5); add("MatrixDeterminant", lambda x: R.MatrixDeterminant(input=x), [f(2, 3, 3)], within=5e-5)
for lo, hi in ((1, 0), (-1, 1), (0, -1), (-1, -1), (2, 1)): add(f"MatrixBandPart {lo} {hi}", lambda x, lo=lo, hi=hi: R.MatrixBandPart(input=x, num_lower=lo, num_upper=hi), [f(2, 4, 5)])
add("MatrixBandPart, from the run", lambda x, lo, hi: R.MatrixBandPart(input=x, num_lower=lo, num_upper=hi), [f(4, 5), np.int32(-1), np.int32(1)], more=[[f(4, 5), np.int32(1), np.int32(-1)]]); add("MatrixBandPart, open sides", lambda x: R.MatrixBandPart(input=x, num_lower=-1, num_upper=0), [f(4, 4)], open=[True], more=[[f(6, 5)]])
add("MatrixDiag", lambda x: [R.MatrixDiag(diagonal=x), R.MatrixDiagV3(diagonal=x, k=1, num_rows=-1, num_cols=-1, padding_value=0.), R.MatrixDiagV3(diagonal=x, k=-2, num_rows=-1, num_cols=-1, padding_value=7.), R.MatrixDiagV2(diagonal=x, k=0, num_rows=4, num_cols=6, padding_value=-1.), R.MatrixDiagV2(diagonal=x, k=1, num_rows=6, num_cols=5, padding_value=-1.)], [f(2, 4)])
add("MatrixDiag, open sides", lambda x: R.MatrixDiag(diagonal=x), [f(2, 4)], open=[True], more=[[f(3, 2)]]); add("MatrixDiagPart", lambda x: [R.MatrixDiagPart(input=x), *[R.MatrixDiagPartV3(input=x, k=k, padding_value=0.) for k in (1, -1, 3, -2)]], [f(2, 4, 5)]); add("MatrixDiagPart, more rows", lambda x: [R.MatrixDiagPart(input=x), R.MatrixDiagPartV2(input=x, k=-2, padding_value=0.)], [f(5, 3)])
add("MatrixSetDiag", lambda x, y: [R.MatrixSetDiag(input=x, diagonal=y), R.MatrixSetDiagV3(input=x, diagonal=y, k=1)], [f(2, 4, 5), f(2, 4)]); add("MatrixSetDiag, below", lambda x, y: R.MatrixSetDiagV3(input=x, diagonal=y, k=-2), [f(4, 3), f(2)])
for align in ("RIGHT_LEFT", "LEFT_RIGHT", "LEFT_LEFT", "RIGHT_RIGHT"):
    add("diagonals together " + align, lambda x, y, align=align: [R.MatrixDiagPartV3(input=x, k=[-1, 2], padding_value=9., align=align), R.MatrixSetDiagV3(input=x, diagonal=y, k=[-1, 2], align=align), R.MatrixDiagV3(diagonal=y, k=[-1, 2], num_rows=4, num_cols=5, padding_value=0., align=align)], [f(2, 4, 5), f(2, 4, 4)])

# ── convolutions, pools, normalisation ──
def layer(name, build, x, within=0): batch(name, build, x, within=within)
for pad in ("SAME", "VALID"):
    for s, d in ((1, 1), (2, 1), (1, 2)):
        layer(f"Conv2D {pad} {s} {d}", lambda x, pad=pad, s=s, d=d: R.Conv2D(input=x, filter=f(3, 2, 4, 5), strides=[1, s, s, 1], padding=pad, dilations=[1, d, d, 1]), f(2, 7, 8, 4)); layer(f"DepthwiseConv2dNative {pad} {s} {d}", lambda x, pad=pad, s=s, d=d: R.DepthwiseConv2dNative(input=x, filter=f(3, 3, 4, 1), strides=[1, s, s, 1], padding=pad, dilations=[1, d, d, 1]), f(2, 7, 8, 4))
    layer(f"DepthwiseConv2dNative, two filters {pad}", lambda x, pad=pad: R.DepthwiseConv2dNative(input=x, filter=f(3, 2, 3, 2), strides=[1, 2, 2, 1], padding=pad), f(1, 7, 8, 3)); layer(f"Conv3D {pad}", lambda x, pad=pad: R.Conv3D(input=x, filter=f(2, 3, 3, 2, 4), strides=[1, 1, 2, 2, 1], padding=pad), f(1, 4, 6, 5, 2))
    layer(f"MaxPool {pad}", lambda x, pad=pad: R.MaxPool(input=x, ksize=[1, 3, 2, 1], strides=[1, 2, 2, 1], padding=pad), f(1, 7, 6, 3)); layer(f"AvgPool {pad}", lambda x, pad=pad: R.AvgPool(value=x, ksize=[1, 3, 2, 1], strides=[1, 2, 2, 1], padding=pad), f(1, 7, 6, 3))
    layer(f"MaxPoolV2 {pad}", lambda x, pad=pad: R.MaxPoolV2(input=x, ksize=[1, 2, 2, 1], strides=[1, 1, 2, 1], padding=pad), f(1, 7, 6, 3)); layer(f"pools of volumes {pad}", lambda x, pad=pad: [R.MaxPool3D(input=x, ksize=[1, 2, 2, 2, 1], strides=[1, 2, 1, 2, 1], padding=pad), R.AvgPool3D(input=x, ksize=[1, 2, 3, 2, 1], strides=[1, 1, 2, 2, 1], padding=pad)], f(1, 4, 5, 6, 2))
    for inside in (False, True): layer(f"MaxPoolWithArgmax {pad} {inside}", lambda x, pad=pad, inside=inside: list(R.MaxPoolWithArgmax(input=x, ksize=[1, 2, 2, 1], strides=[1, 2, 2, 1], padding=pad, include_batch_in_index=inside)), f(2, 5, 6, 3))
    size = (13, 15) if pad == "SAME" else (16, 17)
    add(f"Conv2DBackpropInput {pad}", lambda x, pad=pad, size=size: R.Conv2DBackpropInput(input_sizes=[2, *size, 3], filter=f(4, 3, 3, 5), out_backprop=x, strides=[1, 2, 2, 1], padding=pad), [f(2, 7, 8, 5)])
    add(f"Conv2DBackpropInput, sizes from the run {pad}", lambda x, pad=pad: R.Conv2DBackpropInput(input_sizes=R.Pack(values=[R.Shape(input=x)[0], R.Shape(input=x)[1] * 2 + (0 if pad == "SAME" else 1), R.Shape(input=x)[2] * 2 + (0 if pad == "SAME" else 1), 3]), filter=f(3, 3, 3, 5), out_backprop=x, strides=[1, 2, 2, 1], padding=pad), [f(2, 4, 5, 5)], open=[(0, 1, 2)], more=[[f(1, 6, 3, 5)]])
    add(f"DepthwiseConv2dNativeBackpropInput {pad}", lambda x, pad=pad, size=size: R.DepthwiseConv2dNativeBackpropInput(input_sizes=[2, *size, 3], filter=f(4, 3, 3, 2), out_backprop=x, strides=[1, 2, 2, 1], padding=pad), [f(2, 7, 8, 6)])
    add(f"Conv3DBackpropInputV2 {pad}", lambda x, pad=pad: R.Conv3DBackpropInputV2(input_sizes=[1, 6 if pad == "SAME" else 7, 8 if pad == "SAME" else 9, 4 if pad == "SAME" else 5, 2], filter=f(3, 3, 3, 2, 3), out_backprop=x, strides=[1, 2, 2, 2, 1], padding=pad), [f(1, 3, 4, 2, 3)])
    layer(f"ExtractImagePatches {pad}", lambda x, pad=pad: R.ExtractImagePatches(images=x, ksizes=[1, 3, 2, 1], strides=[1, 2, 1, 1], rates=[1, 1, 2, 1], padding=pad), f(1, 6, 7, 2)); layer(f"Dilation2D {pad}", lambda x, pad=pad: R.Dilation2D(input=x, filter=f(3, 2, 2, hi=0), strides=[1, 1, 2, 1], rates=[1, 2, 1, 1], padding=pad), f(1, 6, 7, 2))
layer("Conv2D, own paddings", lambda x: R.Conv2D(input=x, filter=f(3, 3, 4, 5), strides=[1, 2, 2, 1], padding="EXPLICIT", explicit_paddings=[0, 0, 1, 2, 0, 1, 0, 0]), f(1, 7, 8, 4)); layer("Conv2D, groups", lambda x: R.Conv2D(input=x, filter=f(3, 3, 2, 6), strides=[1, 1, 1, 1], padding="SAME"), f(1, 7, 8, 4)); layer("Conv2D 1 x 1", lambda x: R.Conv2D(input=x, filter=f(1, 1, 4, 7), strides=[1, 1, 1, 1], padding="VALID"), f(1, 7, 8, 4))
layer("DepthwiseConv2dNative, one channel", lambda x: R.DepthwiseConv2dNative(input=x, filter=f(3, 3, 1, 1), strides=[1, 1, 1, 1], padding="SAME"), f(1, 5, 6, 1)); add("Conv2D, open sides", lambda x: R.BiasAdd(value=R.Conv2D(input=x, filter=f(3, 3, 3, 4), strides=[1, 2, 2, 1], padding="SAME"), bias=f(4)), [f(1, 7, 8, 3)], open=[(0, 1, 2)], more=[[f(2, 6, 5, 3)]])
add("Conv2D, filters from the run", lambda x, w: R.Conv2D(input=x, filter=w, strides=[1, 1, 1, 1], padding="SAME"), [f(1, 5, 6, 3), f(3, 3, 3, 2)])
add("dilated convolution as blocks", lambda x: R.BatchToSpaceND(input=R.Conv2D(input=R.SpaceToBatchND(input=x, block_shape=[2, 2], paddings=[[2, 3], [2, 2]]), filter=f(3, 3, 3, 4), strides=[1, 1, 1, 1], padding="VALID"), block_shape=[2, 2], crops=[[0, 1], [0, 0]]), [f(1, 7, 8, 3)], open=[(0,)], more=[[f(3, 7, 8, 3)]])
add("BiasAdd, channels first", lambda x: R.BiasAdd(value=x, bias=f(3), data_format="NCHW"), [f(2, 3, 4, 5)]); add("BiasAddV1", lambda x: R.BiasAddV1(value=x, bias=f(3)), [f(2, 3)])
for op in ("FusedBatchNorm", "FusedBatchNormV3"): layer(op, lambda x, op=op: getattr(R, op)(x=x, scale=f(4, lo=.5), offset=f(4), mean=f(4), variance=f(4, lo=.1), epsilon=.001, is_training=False)[0], f(2, 3, 5, 4), within=2e-5)
layer("FusedBatchNormV3, left in training", lambda x: list(R.FusedBatchNormV3(x=x, scale=f(4, lo=.5), offset=f(4), mean=np.float32([]), variance=np.float32([]), epsilon=.001, is_training=True))[:3], f(2, 3, 5, 4), within=2e-5); add("FusedBatchNormV3, scales from the run", lambda x, a, b, c, d: list(R.FusedBatchNormV3(x=x, scale=a, offset=b, mean=c, variance=d, is_training=False))[:3], [f(2, 3, 5, 4), f(4), f(4), f(4), f(4, lo=.1)], within=2e-5)
layer("FusedBatchNormV3, a share of the old", lambda x: list(R.FusedBatchNormV3(x=x, scale=f(4, lo=.5), offset=f(4), mean=f(4), variance=f(4, lo=.1), exponential_avg_factor=.25, is_training=True))[:3], f(2, 3, 5, 4), within=2e-5)
def renamed(old, new, **attributes):              # operators that TensorFlow no longer makes, but still finds in files
    def change(d):
        n = next(n for n in d.node if n.op == old); n.op = new
        for k, v in attributes.items():
            if isinstance(v, bool): n.attr[k].b = v
            elif isinstance(v, int): n.attr[k].i = v
            else: n.attr[k].f = v
    return change
for scaled in (True, False):
    m, v, b, g = f(4), f(4, lo=.1), f(4), f(4)
    def swap(d, scaled=scaled):
        nodes = {n.name: n for n in d.node}; end = nodes["out0"]; n = d.node.add(); n.name, n.op = "norm", "BatchNormWithGlobalNormalization"; n.input.extend(["in0", "m", "v", "b", "g"]); n.attr["T"].type = 1; n.attr["variance_epsilon"].f = .001; n.attr["scale_after_normalization"].b = scaled; end.input[0] = "norm"
    add(f"BatchNormWithGlobalNormalization {scaled}", lambda x, scaled=scaled: (x - tf.constant(m, name="m")) / tf.sqrt(tf.constant(v, name="v") + .001) * (tf.constant(g, name="g") if scaled else tf.constant(g, name="g") * 0. + 1.) + tf.constant(b, name="b"), [f(2, 3, 5, 4)], within=2e-5, change=swap)
layer("LRN", lambda x: [R.LRN(input=x), R.LRN(input=x, depth_radius=2, bias=1.5, alpha=.1, beta=.75)], f(1, 3, 4, 9))

# layouts that TensorFlow computes on graphics cards only: the same with the channels last gives the values
def channels_first(name, op, build, x, rank=4, **kw):
    first, last = [0, rank - 1, *range(1, rank - 1)], [0, *range(2, rank), 1]
    def change(d):
        for n in d.node:
            if n.op != op: continue
            for a in ("strides", "dilations", "ksize"):
                if a in n.attr: v = list(n.attr[a].list.i); n.attr[a].list.i[:] = [v[k] for k in first]
            if n.attr["explicit_paddings"].list.i: v = list(n.attr["explicit_paddings"].list.i); n.attr["explicit_paddings"].list.i[:] = [v[2 * k + e] for k in first for e in (0, 1)]
            n.attr["data_format"].s = b"NCHW" if rank == 4 else b"NCDHW"; picture = n.input[0]; before = d.node.add(); before.CopyFrom(next(m for m in d.node if m.name == "last")); before.name = "to_first"; before.input[0] = picture; before.input[1] = "to_first/order"
            order = d.node.add(); order.CopyFrom(next(m for m in d.node if m.name == "last/perm")); order.name = "to_first/order"; order.attr["value"].tensor.CopyFrom(tf.make_tensor_proto(np.int32(first))); n.input[0] = "to_first"
            next(m for m in d.node if m.name == "last/perm").attr["value"].tensor.CopyFrom(tf.make_tensor_proto(np.int32(last)))
    add(name + ", channels first", lambda x: tf.transpose(build(x), np.arange(rank), name="last"), [x], open=[(0,)], change=change, **kw)
channels_first("Conv2D", "Conv2D", lambda x: R.Conv2D(input=x, filter=f(3, 2, 4, 5), strides=[1, 2, 1, 1], padding="SAME"), f(2, 7, 8, 4)); channels_first("Conv2D, own paddings", "Conv2D", lambda x: R.Conv2D(input=x, filter=f(3, 3, 4, 5), strides=[1, 2, 2, 1], padding="EXPLICIT", explicit_paddings=[0, 0, 1, 2, 0, 1, 0, 0]), f(1, 7, 8, 4))
channels_first("DepthwiseConv2dNative", "DepthwiseConv2dNative", lambda x: R.DepthwiseConv2dNative(input=x, filter=f(3, 3, 4, 2), strides=[1, 1, 1, 1], padding="SAME"), f(2, 7, 8, 4)); channels_first("MaxPool", "MaxPool", lambda x: R.MaxPool(input=x, ksize=[1, 3, 2, 1], strides=[1, 2, 2, 1], padding="SAME"), f(1, 7, 6, 3))
channels_first("AvgPool", "AvgPool", lambda x: R.AvgPool(value=x, ksize=[1, 3, 2, 1], strides=[1, 2, 2, 1], padding="SAME"), f(1, 7, 6, 3)); channels_first("Conv3D", "Conv3D", lambda x: R.Conv3D(input=x, filter=f(2, 3, 3, 2, 4), strides=[1, 1, 2, 2, 1], padding="SAME"), f(1, 4, 6, 5, 2), rank=5)
channels_first("FusedBatchNormV3", "FusedBatchNormV3", lambda x: R.FusedBatchNormV3(x=x, scale=f(4, lo=.5), offset=f(4), mean=f(4), variance=f(4, lo=.1), is_training=False)[0], f(2, 3, 5, 4), within=2e-5); channels_first("FusedBatchNormV3, left in training", "FusedBatchNormV3", lambda x: R.FusedBatchNormV3(x=x, scale=f(4, lo=.5), offset=f(4), mean=np.float32([]), variance=np.float32([]), is_training=True)[0], f(2, 3, 5, 4), within=2e-5)

# one node for several, as TensorFlow's optimizer leaves them: the values are those of the single nodes
def fused(name, op, names, x, build, **attributes):
    def change(d):
        nodes = {n.name: n for n in d.node}; first = nodes["a"]; first.op = op; first.attr["fused_ops"].list.s[:] = [n.encode() for n in names]; extra = []; end = "a"
        for k, n in enumerate(names):
            node = nodes[f"f{k}"]; extra += list(node.input)[1:]; end = node.name
        first.attr["num_args"].i = len(extra); first.input.extend(extra)
        for k, v in attributes.items(): first.attr[k].f = v
        nodes["out0"].input[0] = "a"; keep = [n for n in d.node if n.name not in {f"f{k}" for k in range(len(names))}]; order = [n for n in keep if n.op == "Const"] + [n for n in keep if n.op != "Const"]; copy = [tf.compat.v1.NodeDef.FromString(n.SerializeToString()) for n in order]; del d.node[:]; d.node.extend(copy)
    add(f"{op} with {' '.join(names)}", build, [x], open=[(0,)], change=change)
conv = lambda x, **kw: R.Conv2D(input=x, filter=f(3, 3, 3, 4), strides=[1, 1, 1, 1], padding="SAME", name="a", **kw); bias = lambda y, k=0: R.BiasAdd(value=y, bias=f(4), name=f"f{k}")
fused("a", "_FusedConv2D", ["BiasAdd"], f(1, 5, 6, 3), lambda x: bias(conv(x))); fused("b", "_FusedConv2D", ["BiasAdd", "Relu"], f(1, 5, 6, 3), lambda x: R.Relu(features=bias(conv(x)), name="f1")); fused("c", "_FusedConv2D", ["BiasAdd", "Relu6"], f(1, 5, 6, 3), lambda x: R.Relu6(features=bias(conv(x)), name="f1"))
fused("d", "_FusedConv2D", ["BiasAdd", "LeakyRelu"], f(1, 5, 6, 3), lambda x: R.LeakyRelu(features=bias(conv(x)), alpha=.3, name="f1"), leakyrelu_alpha=.3); fused("e", "_FusedMatMul", ["BiasAdd", "Elu"], f(3, 5), lambda x: R.Elu(features=R.BiasAdd(value=R.MatMul(a=x, b=f(5, 4), name="a"), bias=f(4), name="f0"), name="f1"))
fused("f", "_FusedConv2D", ["FusedBatchNorm", "Relu"], f(1, 5, 6, 3), lambda x: R.Relu(features=R.FusedBatchNormV3(x=conv(x), scale=f(4, lo=.5), offset=f(4), mean=f(4), variance=f(4, lo=.1), epsilon=.001, is_training=False, name="f0")[0], name="f1"), epsilon=.001)
fused("g", "_FusedDepthwiseConv2dNative", ["BiasAdd", "Relu"], f(1, 5, 6, 4), lambda x: R.Relu(features=bias(R.DepthwiseConv2dNative(input=x, filter=f(3, 3, 4, 1), strides=[1, 1, 1, 1], padding="SAME", name="a")), name="f1"))

# ── shapes ──
batch("Reshape", lambda x: [R.Reshape(tensor=x, shape=[-1, 6]), R.Reshape(tensor=x, shape=[-1]), R.Reshape(tensor=x, shape=R.Pack(values=[R.Shape(input=x)[0], 6]))], f(2, 3, 2)); add("Reshape, two open sides", lambda x: R.Reshape(tensor=x, shape=R.Pack(values=[R.Shape(input=x)[0], R.Shape(input=x)[1] * R.Shape(input=x)[2], 3])), [f(2, 4, 5, 3)], open=[(0, 1, 2)], more=[[f(1, 2, 7, 3)]])
add("Reshape, a shape from the run", lambda x, s: R.Reshape(tensor=x, shape=s), [f(4, 3), np.int32([2, 6])], more=[[f(4, 3), np.int32([-1, 2])]]); add("Reshape to a scalar and back", lambda x: R.Reshape(tensor=R.Reshape(tensor=x, shape=np.int32([])), shape=[1, 1]), [f(1)]); batch("ExpandDims Squeeze", lambda x: [R.ExpandDims(input=x, axis=1), R.ExpandDims(input=x, axis=-1), R.Squeeze(input=R.ExpandDims(input=x, axis=2), axis=[2]), R.Squeeze(input=R.ExpandDims(input=x, axis=2), axis=[-2])], f(2, 3, 4))
add("Squeeze everything", lambda x: R.Squeeze(input=x), [f(1, 3, 1, 4)]); batch("Transpose", lambda x: [R.Transpose(x=x, perm=[0, 2, 1]), R.Transpose(x=x, perm=[2, 0, 1])], f(2, 3, 4)); batch("Shape Size Rank", lambda x: [R.Shape(input=x), R.Shape(input=x, out_type="int64"), R.Size(input=x), R.Rank(input=x), *R.ShapeN(input=[x, x])], f(2, 3, 4)); add("Shape of an open one", lambda x: [R.Shape(input=x), R.Size(input=x)], [f(2, 3)], open=[True], more=[[f(5, 1)]])
add("Pack Unpack", lambda a, b: [R.Pack(values=[a, b], axis=1), R.Pack(values=[a, b]), R.Pack(values=[a, b], axis=-1), R.Pack(values=[a]), *R.Unpack(value=a, num=2), *R.Unpack(value=a, num=3, axis=-1)], [f(2, 3), f(2, 3)]); batch("Split", lambda x: [*R.Split(axis=1, value=x, num_split=3), *R.Split(axis=-1, value=x, num_split=2), R.Split(axis=1, value=x, num_split=1)[0]], f(2, 6, 4))
batch("SplitV", lambda x: [*R.SplitV(value=x, size_splits=[1, -1, 2], axis=1, num_split=3), *R.SplitV(value=x, size_splits=[3, 1], axis=-1, num_split=2)], f(2, 6, 4)); add("SplitV, an open side", lambda x: R.SplitV(value=x, size_splits=[1, -1, 2], axis=1, num_split=3), [f(2, 6)], open=[True], more=[[f(1, 5)]])
batch("Concat ConcatV2", lambda x: [R.ConcatV2(values=[x, x * 2., f(1, 3)], axis=0) if False else R.ConcatV2(values=[x, x * 2.], axis=0), R.ConcatV2(values=[x, x, x], axis=-1), R.Concat(concat_dim=1, values=[x, -x]), R.ConcatV2(values=[x, x[:, :1]], axis=1)], f(2, 3)); add("Fill BroadcastTo Tile", lambda x: [R.Fill(dims=[2, 3], value=x[0, 0]), R.BroadcastTo(input=x, shape=[2, 3, 4]), R.Tile(input=x, multiples=[2, 3])], [f(3, 1)])
add("Fill BroadcastTo Tile, sizes from the run", lambda x, s: [R.Fill(dims=s, value=2.5), R.BroadcastTo(input=x, shape=s), R.Tile(input=x, multiples=s)], [f(3, 1), np.int32([3, 4])]); add("BroadcastArgs", lambda a, b: R.BroadcastArgs(s0=a, s1=b), [np.int32([3, 1]), np.int32([2, 1, 4])])
batch("Pad PadV2 MirrorPad", lambda x: [R.Pad(input=x, paddings=[[0, 0], [1, 2]]), R.PadV2(input=x, paddings=[[1, 0], [0, 1]], constant_values=5.), R.MirrorPad(input=x, paddings=[[0, 0], [2, 1]], mode="REFLECT"), R.MirrorPad(input=x, paddings=[[0, 0], [2, 1]], mode="SYMMETRIC")], f(2, 4)); add("Pad, sizes from the run", lambda x, p: R.Pad(input=x, paddings=p), [f(2, 3), np.int32([[1, 0], [2, 1]])])
batch("Slice", lambda x: [R.Slice(input=x, begin=[0, 1], size=[-1, 2]), R.Slice(input=x, begin=[1, 0], size=[1, -1])], f(2, 4)); add("Slice, places from the run", lambda x, a, b: R.Slice(input=x, begin=a, size=b), [f(4, 5), np.int32([1, 2]), np.int32([2, -1])], more=[[f(4, 5), np.int32([0, 1]), np.int32([-1, 3])]])
cuts = {"[1:3]": lambda x: x[1:3], "[..., 1]": lambda x: x[..., 1], "[:, -1]": lambda x: x[:, -1], "[:, ::-1]": lambda x: x[:, ::-1], "[:, 3:0:-2]": lambda x: x[:, 3:0:-2], "[:, None, 1:]": lambda x: x[:, None, 1:], "[..., None]": lambda x: x[..., None], "[0]": lambda x: x[0], "[:, 1, ..., 0]": lambda x: x[:, 1, ..., 0],
        "[None, ..., :2, None]": lambda x: x[None, ..., :2, None], "[:, -3:-1]": lambda x: x[:, -3:-1], "[:, 9:]": lambda x: x[:, 1:99], "[...]": lambda x: x[...], "[:, 1:1]": lambda x: R.Shape(input=x[:, 1:1]), "[0, ..., None, 1:, 2]": lambda x: x[0, ..., None, 1:, 2]}
for n, cut in cuts.items(): add("StridedSlice " + n, lambda x, cut=cut: cut(x), [f(4, 5, 3)]); add("StridedSlice of an open one " + n, lambda x, cut=cut: cut(x), [f(4, 5, 3)], open=[True], more=[[f(3, 4, 6)]])
add("StridedSlice, places from the run", lambda x, a, b: [x[a:b], x[:, a:], x[a], x[:, b - 7], x[a, :, None], x[..., -a]], [f(4, 5, 3), np.int32(1), np.int32(3)], more=[[f(4, 5, 3), np.int32(2), np.int32(4)]]); add("StridedSlice, the last one from the run", lambda x, a: x[a], [f(4, 3), np.int32(-1)])
batch("Reverse", lambda x: [R.ReverseV2(tensor=x, axis=[1]), R.ReverseV2(tensor=x, axis=[0, -1]), R.Reverse(tensor=x, dims=[False, True, False])], f(2, 3, 4)); add("ReverseSequence", lambda x: [R.ReverseSequence(input=x, seq_lengths=[2, 4, 1], seq_dim=1, batch_dim=0), R.ReverseSequence(input=x, seq_lengths=[2, 1, 3, 3], seq_dim=0, batch_dim=1), R.ReverseSequence(input=x, seq_lengths=[2, 1, 3], seq_dim=2, batch_dim=0)], [f(3, 4, 3)])
batch("Roll", lambda x: [R.Roll(input=x, shift=[1], axis=[0]), R.Roll(input=x, shift=[-2, 1], axis=[1, 2]), R.Roll(input=x, shift=[4], axis=[1])], f(2, 4, 3))
batch("SpaceToBatchND", lambda x: [R.SpaceToBatchND(input=x, block_shape=[2, 3], paddings=[[0, 0], [1, 0]]), R.SpaceToBatchND(input=x, block_shape=[2], paddings=[[1, 1]]), R.SpaceToBatch(input=x, paddings=[[0, 0], [0, 1]], block_size=2)], f(2, 4, 5, 2)); add("BatchToSpaceND", lambda x: [R.BatchToSpaceND(input=x, block_shape=[2, 3], crops=[[0, 0], [1, 0]]), R.BatchToSpace(input=x, crops=[[1, 0], [0, 2]], block_size=2)], [f(12, 2, 3, 2)], open=[(0,)], more=[[f(24, 2, 3, 2)]])
add("SpaceToBatchND, open sides", lambda x: R.BatchToSpaceND(input=R.SpaceToBatchND(input=x, block_shape=[2, 2], paddings=[[1, 1], [0, 0]]), block_shape=[2, 2], crops=[[1, 1], [0, 0]]), [f(1, 4, 6, 2)], open=[(0, 1, 2)], more=[[f(2, 6, 2, 2)]])
batch("SpaceToDepth", lambda x: R.SpaceToDepth(input=x, block_size=2), f(1, 4, 6, 3)); batch("DepthToSpace", lambda x: R.DepthToSpace(input=x, block_size=2), f(1, 2, 3, 8)); add("InvertPermutation", lambda x: [R.InvertPermutation(x=x), R.InvertPermutation(x=[2, 0, 1])], [np.int32([3, 0, 1, 2])])

# ── rows of numbers, choosing, summing up, sorting ──
add("Range LinSpace", lambda a: [R.Range(start=0, limit=a, delta=2), R.Range(start=1., limit=2.6, delta=.5), R.LinSpace(start=-1., stop=2., num=7), R.LinSpace(start=3., stop=9., num=1)], [np.int32(9)], more=[[np.int32(4)]])
for ax in (-1, 0, 1): add(f"OneHot {ax}", lambda x, ax=ax: R.OneHot(indices=x, depth=5, on_value=2., off_value=-1., axis=ax), [np.int32([[0, 4, 2], [5, -1, 1]])], open=[True] if ax == -1 else None)
for ax in (0, 1, -1): add(f"GatherV2 {ax}", lambda x, at, ax=ax: [R.GatherV2(params=x, indices=at, axis=ax), R.GatherV2(params=x, indices=[1], axis=ax), R.GatherV2(params=x, indices=1, axis=ax), R.GatherV2(params=x, indices=at[0, 0], axis=ax)], [f(3, 4, 5), i(2, 3, lo=0, hi=3)])
add("Gather, an embedding", lambda at: R.Gather(params=f(9, 4), indices=at), [i(2, 3, lo=0, hi=9)], open=[True], more=[[i(1, 5, lo=0, hi=9)]]); add("GatherV2, one place in an open list", lambda x, at: R.GatherV2(params=x, indices=at, axis=0), [f(5, 3), np.int32([1])], open=[(), True], more=[[f(5, 3), np.int32([4, 0, 2])]])
add("GatherV2, batches", lambda x, at: [R.GatherV2(params=x, indices=at, axis=1, batch_dims=1), R.GatherV2(params=x, indices=at, axis=2, batch_dims=1)], [f(2, 4, 5, 3), i(2, 3, lo=0, hi=4)]); add("GatherNd", lambda x: [R.GatherNd(params=x, indices=[[0, 1], [2, 0]]), R.GatherNd(params=x, indices=[[[1]], [[2]]]), R.GatherNd(params=x, indices=[[0, 1, 2]])], [f(3, 4, 5)])
add("ScatterNd", lambda x: [R.ScatterNd(indices=[[1], [3], [1]], updates=x, shape=[5, 4]), R.ScatterNd(indices=[[[0, 1], [2, 2], [1, 0], [0, 1]]] * 3, updates=x, shape=[3, 3])], [f(3, 4)])
add("TensorScatter", lambda x, u: [getattr(R, "TensorScatter" + n)(tensor=x, indices=[[1], [3]], updates=u) for n in ("Update", "Add", "Sub", "Max", "Min")], [f(5, 4), f(2, 4)]); add("SparseToDense", lambda x: [R.SparseToDense(sparse_indices=[[0, 1], [2, 3]], output_shape=[3, 4], sparse_values=x, default_value=-1.), R.SparseToDense(sparse_indices=[1, 4], output_shape=[6], sparse_values=3., default_value=0.)], [f(2)])
rows = np.int32([0, 0, 2, 2, 3])
for n in ("Sum", "Mean", "Prod", "Max", "Min"):
    add("Segment" + n, lambda x, at, n=n: [getattr(R, "Segment" + n)(data=x, segment_ids=at), getattr(R, "Segment" + n)(data=x[:, 0], segment_ids=rows)], [f(5, 3), rows])
    if n != "Mean": add("UnsortedSegment" + n, lambda x, at, n=n: [getattr(R, "UnsortedSegment" + n)(data=x, segment_ids=at, num_segments=5) if n in ("Sum", "Prod") else getattr(R, "UnsortedSegment" + n)(data=x, segment_ids=at, num_segments=4)], [f(5, 3), np.int32([3, 0, -1, 1, 2])])
add("UnsortedSegmentSum, two dimensions of places", lambda x: R.UnsortedSegmentSum(data=x, segment_ids=[[0, 2, 1], [2, 2, -1]], num_segments=3), [f(2, 3, 4)]); add("segments of whole numbers", lambda x: [R.SegmentMax(data=x, segment_ids=[0, 0, 1, 2]), R.SegmentSum(data=x, segment_ids=[0, 0, 1, 2]), R.SegmentMean(data=x * 1., segment_ids=[0, 0, 1, 2]) if False else R.SegmentMin(data=x, segment_ids=[0, 0, 1, 2])], [i(4, 3)])
add("SparseSegment", lambda x: [R.SparseSegmentSum(data=x, indices=[0, 3, 1, 1], segment_ids=[0, 0, 1, 2]), R.SparseSegmentMean(data=x, indices=[0, 3, 1, 1], segment_ids=[0, 0, 1, 2]), R.SparseSegmentSqrtN(data=x, indices=[0, 3, 1, 1], segment_ids=[0, 0, 0, 2]), R.SparseSegmentSumWithNumSegments(data=x, indices=[0, 3], segment_ids=[0, 2], num_segments=5), R.SparseSegmentMeanWithNumSegments(data=x, indices=[0, 3], segment_ids=[1, 1], num_segments=3)], [f(4, 3)])
add("DynamicStitch DynamicPartition", lambda x, y: [R.DynamicStitch(indices=[[0, 2], [3, 1, 2]], data=[x, y]), *R.DynamicPartition(data=y, partitions=[1, 0, 1], num_partitions=2), R.ParallelDynamicStitch(indices=[1, [0, 2]], data=[x[0], x])], [f(2, 4), f(3, 4)]); add("Where", lambda x: R.Where(condition=x > 0.), [f(3, 4)], open=[True], more=[[f(2, 6)]])
batch("TopKV2", lambda x: [*R.TopKV2(input=x, k=3), R.NthElement(input=x, n=1), R.NthElement(input=x, n=1, reverse=True)], f(2, 7))
def topk(d): n = next(n for n in d.node if n.op == "TopKV2"); n.op = "TopK"; del n.input[1]; n.attr["k"].i = 2; n.attr.pop("Tk", None); n.attr.pop("index_type", None)
add("TopK", lambda x: list(R.TopKV2(input=x, k=2)), [f(2, 7)], change=topk); add("TopKV2, a number from the run", lambda x, k: list(R.TopKV2(input=x, k=k)), [f(2, 7), np.int32(3)], more=[[f(2, 7), np.int32(5)]])
add("Unique", lambda x: [*R.Unique(x=x), *R.UniqueWithCounts(x=x), *R.UniqueV2(x=R.Reshape(tensor=x, shape=[4, 2]), axis=[0])], [np.int32([3, 1, 3, 2, 3, 1, 9, 9])]); add("ListDiff", lambda x, y: list(R.ListDiff(x=x, y=y)), [np.int32([1, 2, 3, 4, 5, 3]), np.int32([1, 3, 7])]); add("InTopK", lambda x, t: [R.InTopK(predictions=x, targets=t, k=2), R.InTopKV2(predictions=x, targets=t, k=1)], [f(6, 5), i(6, lo=0, hi=5)])
add("Bincount", lambda x, w: [R.Bincount(arr=x, size=5, weights=np.float32([])), R.Bincount(arr=x, size=5, weights=w), R.DenseBincount(input=x, size=4, weights=w), R.DenseBincount(input=x, size=9, weights=np.int32([]), binary_output=True), R.DenseBincount(input=R.Reshape(tensor=x, shape=[2, 4]), size=8, weights=np.int32([]))], [i(8, lo=0, hi=7), f(8)]); add("Bucketize", lambda x: [R.Bucketize(input=x, boundaries=[-1., 0., 2.]), R.Bucketize(input=R.Cast(x=x, DstT="int32"), boundaries=[-1., 0., 2.])], [f(3, 5)])

# ── boxes ──
def boxes(n, *front): a = f(*front, n, 2, lo=0, hi=.6); return np.concatenate([a, a + f(*front, n, 2, lo=.1, hi=.5)], -1)
b, s = boxes(12), f(12, lo=0, hi=1); add("NonMaxSuppression", lambda b, s: [R.NonMaxSuppression(boxes=b, scores=s, max_output_size=5), R.NonMaxSuppression(boxes=b, scores=s, max_output_size=9, iou_threshold=.2), R.NonMaxSuppressionV2(boxes=b, scores=s, max_output_size=9, iou_threshold=.3), R.NonMaxSuppressionV3(boxes=b, scores=s, max_output_size=9, iou_threshold=.3, score_threshold=.5)], [b, s])
for full in (False, True): add(f"NonMaxSuppressionV4 V5 {full}", lambda b, s, full=full: [*R.NonMaxSuppressionV4(boxes=b, scores=s, max_output_size=8, iou_threshold=.3, score_threshold=.4, pad_to_max_output_size=full), *[v for g in (0., .5) for v in R.NonMaxSuppressionV5(boxes=b, scores=s, max_output_size=8, iou_threshold=.3, score_threshold=.2, soft_nms_sigma=g, pad_to_max_output_size=full)]], [b, s], within=2e-6)
add("NonMaxSuppressionV3, no box", lambda b, s: R.Shape(input=R.NonMaxSuppressionV3(boxes=b, scores=s, max_output_size=9, iou_threshold=.3, score_threshold=5.)), [b, s])
for own in (False, True):
    for per in (False, True): add(f"CombinedNonMaxSuppression {own} {per}", lambda b, s, per=per: list(R.CombinedNonMaxSuppression(boxes=b, scores=s, max_output_size_per_class=3, max_total_size=7, iou_threshold=.4, score_threshold=.3, pad_per_class=per, clip_boxes=not per)), [boxes(10, 2, 3).transpose(0, 2, 1, 3) if own else boxes(10, 2)[:, :, None], f(2, 10, 3, lo=0, hi=1)], open=[(0, 1), (0, 1)], more=[[boxes(6, 1, 3).transpose(0, 2, 1, 3) if own else boxes(6, 1)[:, :, None], f(1, 6, 3, lo=0, hi=1)]])
add("CombinedNonMaxSuppression, no box", lambda b, s: list(R.CombinedNonMaxSuppression(boxes=b, scores=s, max_output_size_per_class=3, max_total_size=7, iou_threshold=.4, score_threshold=3.)), [boxes(10, 2)[:, :, None], f(2, 10, 3, lo=0, hi=1)]); add("CombinedNonMaxSuppression, more than there are", lambda b, s: list(R.CombinedNonMaxSuppression(boxes=b, scores=s, max_output_size_per_class=9, max_total_size=40, iou_threshold=.9, score_threshold=0.)), [boxes(3, 2)[:, :, None], f(2, 3, 2, lo=0, hi=1)])

# ── pictures ──
picture = f(1, 5, 7, 3, lo=0, hi=1)
for size in ((9, 11), (3, 4), (10, 14), (1, 1), (5, 7)):
    for kw in (dict(), dict(align_corners=True), dict(half_pixel_centers=True)):
        layer(f"Resize {size} {kw}", lambda x, size=size, kw=kw: [R.ResizeBilinear(images=x, size=size, **kw), R.ResizeNearestNeighbor(images=x, size=size, **kw)], picture); layer(f"ResizeBicubic {size} {kw}", lambda x, size=size, kw=kw: R.ResizeBicubic(images=x, size=size, **kw), picture, within=.002)
    for corners in (False, True): layer(f"ResizeArea {size} {corners}", lambda x, size=size, corners=corners: R.ResizeArea(images=x, size=size, align_corners=corners), picture)
add("ResizeBilinear, twice an open size", lambda x: R.ResizeBilinear(images=x, size=R.Shape(input=x)[1:3] * 2, half_pixel_centers=True), [picture], open=[(0, 1, 2)], more=[[f(2, 4, 3, 3)]]); add("ResizeBilinear of whole numbers", lambda x: [R.ResizeBilinear(images=x, size=[4, 9]), R.ResizeNearestNeighbor(images=x, size=[4, 9])], [i(1, 5, 7, 3, lo=0, hi=255, t=np.uint8)])
for method in ("bilinear", "nearest"): add("CropAndResize " + method, lambda x, b, k, method=method: R.CropAndResize(image=x, boxes=b, box_ind=k, crop_size=[4, 3], method=method, extrapolation_value=-1.), [f(2, 6, 7, 3), np.float32([[0, 0, 1, 1], [.2, .1, .7, .9], [.8, .9, .1, .2], [-.3, .2, 1.4, .6]]), np.int32([0, 1, 1, 0])], open=[(0,), (0,), (0,)], more=[[f(1, 6, 7, 3), np.float32([[.1, .2, .6, .5]]), np.int32([0])]])
colours = f(2, 4, 5, 3, lo=0, hi=1); colours[0, 0, :3] = [[.5, .5, .5], [0, 0, 0], [1, .2, .2]]
batch("colours", lambda x: [R.RGBToHSV(images=x), R.HSVToRGB(images=x), R.AdjustHue(images=x, delta=.3), R.AdjustHue(images=x, delta=-.7), R.AdjustSaturation(images=x, scale=.5), R.AdjustSaturation(images=x, scale=3.), R.AdjustContrastv2(images=x, contrast_factor=1.7)], colours, within=3e-6, other=f(1, 4, 5, 3, lo=0, hi=1))
add("colours below 0", lambda x: [R.AdjustHue(images=x, delta=.3), R.AdjustSaturation(images=x, scale=.5)], [f(1, 3, 4, 3, lo=-1, hi=1)], within=3e-6)

# ── rounding to steps ──
x = f(4, 9, lo=-8, hi=8); add("FakeQuant", lambda x: [R.FakeQuantWithMinMaxArgs(inputs=x), R.FakeQuantWithMinMaxArgs(inputs=x, min=-1.3, max=5.1, num_bits=6, narrow_range=True), R.FakeQuantWithMinMaxVars(inputs=x, min=-2.2, max=6.9), R.FakeQuantWithMinMaxVars(inputs=x, min=0., max=0.), R.FakeQuantWithMinMaxVarsPerChannel(inputs=x, min=np.float32([-1, -2, 0, -5, -.1, -3, -9, 0, -1]), max=np.float32([1, 3, 4, 0, .2, 9, 1, 0, 6]))], [x])
add("QuantizeAndDequantize", lambda x: [R.QuantizeAndDequantizeV2(input=x, input_min=0., input_max=0.), R.QuantizeAndDequantizeV2(input=x, input_min=-3., input_max=5., range_given=True, num_bits=6), R.QuantizeAndDequantizeV2(input=x, input_min=0., input_max=5., range_given=True, signed_input=False, round_mode="HALF_UP"), R.QuantizeAndDequantizeV3(input=x, input_min=-4., input_max=4., num_bits=8, narrow_range=True), R.QuantizeAndDequantizeV4(input=x, input_min=np.float32([-1, -2, -3, -4]), input_max=np.float32([3, 2, 1, 5]), range_given=True, axis=0), R.QuantizeAndDequantizeV2(input=x, input_min=np.zeros(9, np.float32), input_max=np.zeros(9, np.float32), axis=1)], [x])

# ── random numbers: their range and their mean, not their sequence ──
about = lambda y, by: R.Round(x=R.Mean(input=y, axis=[0, 1]) * by) / by
add("random numbers", lambda x: [R.All(input=R.RandomUniform(shape=[60, 70], dtype="float32", seed=3) < 1., axis=[0, 1]), about(R.RandomUniform(shape=[60, 70], dtype="float32", seed=5), 4.), about(R.RandomStandardNormal(shape=[60, 70], dtype="float32", seed=4), 4.), about(R.Square(x=R.RandomStandardNormal(shape=[60, 70], dtype="float32", seed=4)), 4.), about(R.Cast(x=R.RandomUniformInt(shape=[60, 70], minval=2, maxval=9, seed=4), DstT="float32"), 1.), R.Sum(input=R.RandomShuffle(value=x, seed=1), axis=[0])], [f(6, 3)])

# ── graphs as they are ──
@tf.function
def half(x): return x * .5 + 1.
@tf.function
def twice(x, y): a, b = tf.math.top_k(x, 2); return half(a) + y, b
add("functions", lambda x: twice(x, half(x[:, :2])), [f(3, 5)]); add("inputs whose shape only the caller knows", lambda x: R.Mean(input=R.Relu(features=x), axis=[1]), [f(2, 5)], open=[None], options={0: [-1, 5]}, more=[[f(4, 5)]])
def control(x):
    with tf.control_dependencies([tf.debugging.assert_non_negative(tf.abs(x)), tf.no_op()]): return tf.identity(x) * 2.

# branches and loops: as nodes that name functions, and as Switch, Merge, Enter and Exit between the others
for way in ("functions", "nodes"):
    (v1.enable_control_flow_v2 if way == "functions" else v1.disable_control_flow_v2)(); go = lambda name, build, inputs, **kw: add(f"{name} ({way})", build, inputs, **{"named": True, **kw}); yes, no = np.bool_(True), np.bool_(False)
    go("a branch", lambda c, x, y: tf.cond(c, lambda: x * 2. + y, lambda: x - 1.), [yes, f(2, 3), f(3)], more=[[no, f(2, 3), f(3)]])
    go("a branch with two results", lambda c, x: tf.cond(c, lambda: (x[:1], tf.constant(1)), lambda: (tf.concat([x, x], 0), tf.constant(2))), [yes, f(2, 3)], more=[[no, f(2, 3)]], named=False)
    go("branches in branches", lambda a, b, x: tf.cond(a, lambda: tf.cond(b, lambda: x + 1., lambda: x + 2.) * 2., lambda: tf.cond(b, lambda: x * 3., lambda: tf.cond(a, lambda: x, lambda: -x))), [yes, yes, f(3)], more=[[yes, no, f(3)], [no, yes, f(3)], [no, no, f(3)]])
    go("two branches with one condition", lambda c, x: tf.cond(c, lambda: tf.cond(c, lambda: x + 1., lambda: x) * 5., lambda: x * 3.) + tf.cond(c, lambda: tf.ones([3]), lambda: x), [yes, f(3)], more=[[no, f(3)]])
    go("a branch by the shape", lambda x: tf.cond(R.Shape(input=x)[0] > 2, lambda: x[:2], lambda: x), [f(3, 2)], open=[(0,)], more=[[f(1, 2)]]); go("a branch by a constant", lambda x: tf.cond(tf.constant(True), lambda: x + 1., lambda: x), [f(3)])
    go("a loop", lambda n, x: tf.while_loop(lambda k, y: k < n, lambda k, y: (k + 1, y * 1.5 + 1.), [0, x])[1], [np.int32(4), f(2, 3)], more=[[np.int32(0), f(2, 3)], [np.int32(1), f(2, 3)]])
    go("a loop with weights", lambda x: tf.while_loop(lambda k, y: k < 3, lambda k, y: (k + 1, tf.tanh(tf.matmul(y, f(4, 4)) + f(4))), [0, x])[1], [f(2, 4)], open=[(0,)], more=[[f(3, 4)]])
    go("a loop until a value", lambda x: list(tf.while_loop(lambda y, s: tf.reduce_sum(y) < 50., lambda y, s: (y * 2., s + y), [x, x * 0.])), [f(3, lo=1, hi=2)])
    go("a loop that makes its value longer", lambda n, x: tf.while_loop(lambda k, y: k < n, lambda k, y: (k + 1, tf.concat([y, x * tf.cast(k, tf.float32)], 0)), [0, x], shape_invariants=[tf.TensorShape([]), tf.TensorShape([None, 2])])[1], [np.int32(3), f(1, 2)], more=[[np.int32(0), f(1, 2)]])
    go("a loop in a loop", lambda x: tf.while_loop(lambda a, y: a < 3, lambda a, y: (a + 1, tf.while_loop(lambda b, z: b < a, lambda b, z: (b + 1, z + tf.cast(a * 10 + b, tf.float32)), [0, y])[1] * .5), [0, x])[1], [f(2)])
    go("a branch in a loop", lambda x: tf.while_loop(lambda k, y: k < 5, lambda k, y: (k + 1, tf.cond(tf.equal(k % 2, 0), lambda: y + 1., lambda: y * 2.)), [0, x])[1], [f(2)]); go("a loop in a branch", lambda c, x: tf.cond(c, lambda: tf.while_loop(lambda k, y: k < 3, lambda k, y: (k + 1, y + x), [0, x])[1], lambda: x), [yes, f(2)], more=[[no, f(2)]])
    def collect(x, w):
        steps = R.Shape(input=x)[0]; taken = tf.TensorArray(tf.float32, steps, element_shape=x.shape[1:]).unstack(x); made = tf.TensorArray(tf.float32, steps)
        def step(t, h, made): h = tf.tanh(tf.matmul(taken.read(t), w) + h); return t + 1, h, made.write(t, h * 2.)
        _, h, made = tf.while_loop(lambda t, h, made: t < steps, step, [0, tf.zeros([R.Shape(input=x)[1], 4]), made]); return made.stack(), h
    w = f(3, 4); go("a list that a loop fills", lambda x: collect(x, w), [f(5, 2, 3)], open=[(0, 1)], more=[[f(3, 4, 3)]]); go("a list that a loop fills, sizes known", lambda x: collect(x, w), [f(5, 2, 3)])
    def last(x):
        made = tf.TensorArray(tf.float32, 1, element_shape=[None, 3], clear_after_read=False); return tf.while_loop(lambda t, m: t < 4, lambda t, m: (t + 1, m.write(0, x * tf.cast(t, tf.float32))), [0, made])[1].read(0)
    go("a list of the last value", last, [f(2, 3)], open=[(0,)], more=[[f(3, 3)]])
    def partly(x): made = tf.TensorArray(tf.float32, 6, element_shape=[3]); return tf.while_loop(lambda t, m: t < 4, lambda t, m: (t + 1, m.write(t, x * tf.cast(t, tf.float32))), [0, made])[1].stack()
    go("a list that a loop fills in part", partly, [f(3)])
    def backwards(x):
        made = tf.TensorArray(tf.float32, 4, element_shape=[3]); return tf.while_loop(lambda t, m: t < 4, lambda t, m: (t + 1, m.write(3 - t, x * tf.cast(t, tf.float32))), [0, made])[1].stack()
    go("a list filled from the end", backwards, [f(3)])
    go("a list without a loop", lambda x: (lambda a: [a.stack(), a.gather([2, 0]), a.read(1), a.size()])(tf.TensorArray(tf.float32, 3, element_shape=[2], clear_after_read=False).write(0, x).write(2, x * 2.).write(1, x + 1.)), [f(2)]); go("a list from rows", lambda x: (lambda a: [a.stack(), a.concat()])(tf.TensorArray(tf.float32, 3, element_shape=[2, 2], clear_after_read=False).unstack(x)), [f(3, 2, 2)])
v1.enable_control_flow_v2()
def pushed(x): h = R.EmptyTensorList(element_shape=[2], max_num_elements=-1, element_dtype="float32"); h = R.TensorListPushBack(input_handle=h, tensor=x); h = R.TensorListPushBack(input_handle=h, tensor=x * 2.); h = R.TensorListPushBack(input_handle=h, tensor=x * 3.); h, y = R.TensorListPopBack(input_handle=h, element_shape=[2], element_dtype="float32"); return R.TensorListStack(input_handle=h, element_shape=[2], element_dtype="float32"), y, R.TensorListLength(input_handle=h)
add("a list that grows and shrinks", pushed, [f(2)])

# masks
mask = lambda n: tf.linalg.band_part(tf.ones([n, n], tf.bool), -1, 0)
add("a causal mask", lambda x: [mask(5), mask(5)[None, None, :, :], tf.logical_and(tf.fill(tf.shape(x), True), mask(5)[None, None, :, :]), tf.where(tf.logical_and(tf.fill(tf.shape(x), True), mask(5)[None, None, :, :]), x, tf.constant(-1e9))], [f(2, 2, 5, 5)], open=[(0,)], more=[[f(3, 2, 5, 5)]])
def attention(q, k, v, scale, bias): s = tf.einsum("BTNH,BSNH->BNTS", q, k) * scale; return tf.einsum("BNTS,BSNH->BTNH", tf.nn.softmax(bias(s)), v)
three = [f(2, 5, 2, 4), f(2, 5, 2, 4), f(2, 5, 2, 4)]; opened = dict(open=[(0,)] * 3, more=[[f(3, 5, 2, 4), f(3, 5, 2, 4), f(3, 5, 2, 4)]])
add("attention", lambda q, k, v: attention(q, k, v, .5, lambda s: s), three, **opened); add("attention with a causal mask", lambda q, k, v: attention(q, k, v, .5, lambda s: tf.where(tf.logical_and(tf.fill(tf.shape(s), True), mask(5)[None, None, :, :]), s, tf.constant(-1e9))), three, **opened)
line = lambda x: tf.range(tf.shape(x)[0])
add("masks from places", lambda x: [tf.range(6)[:, None] >= tf.range(6)[None, :], tf.where(tf.range(6)[:, None] < tf.range(6)[None, :], 1., x), tf.equal(tf.range(6)[:, None], tf.range(6)[None, :]), tf.range(6)[:, None] * tf.range(6)[None, :], tf.maximum(tf.range(6)[:, None], tf.range(6)[None, :]), tf.where(tf.range(6)[:, None] < 3, tf.range(6)[None, :], -1)], [f(6, 6)])
add("masks from places, open sides", lambda x: [line(x)[:, None] >= line(x)[None, :], tf.where(line(x)[:, None] < line(x)[None, :], 1., x), tf.equal(line(x)[:, None], line(x)[None, :]), line(x)[:, None] - line(x)[None, :], tf.minimum(line(x)[:, None], line(x)[None, :])], [f(6, 6)], open=[True], more=[[f(4, 4)]])
add("attention with a fixed mask", lambda q, k, v: attention(q, k, v, .5, lambda s: tf.where(tf.constant(np.tril(np.ones((1, 1, 5, 5), bool))), s, tf.constant(-1e9))), three, **opened); add("attention with a mask that is added", lambda q, k, v: attention(q, k, v, .5, lambda s: s + (1. - tf.cast(mask(5), tf.float32)) * -1e9), three, **opened)

# spectra
x = f(2, 3, 8); pair = lambda x: tf.complex(x, x[..., ::-1] * 2.)
for n in ("", "2D", "3D"): add(f"FFT{n} IFFT{n}", lambda x, n=n: [getattr(R, "FFT" + n)(input=pair(x)), getattr(R, "IFFT" + n)(input=pair(x))], [x], open=[(0,)], within=2e-5)
for n, sizes in (("", [[8], [6], [13]]), ("2D", [[3, 8], [4, 5]])):
    for size in sizes: add(f"RFFT{n} {size}", lambda x, n=n, size=size: getattr(R, "RFFT" + n)(input=x, fft_length=size), [x], open=[(0,)], within=2e-5); add(f"IRFFT{n} {size}", lambda x, n=n, size=size: getattr(R, "IRFFT" + n)(input=pair(x), fft_length=size), [x], open=[(0,)], within=2e-5)
add("complex numbers", lambda x: [tf.abs(pair(x)), tf.math.angle(pair(x)), tf.math.real(pair(x)), tf.math.imag(pair(x)), tf.math.conj(pair(x)), pair(x) * pair(x[0]), pair(x) / pair(x + 3.), pair(x) + pair(x[:1]), pair(x) - pair(x), -pair(x), tf.square(pair(x)), tf.cast(x, tf.complex64) * pair(x)], [x], within=2e-5)
add("complex numbers on the move", lambda x: [tf.transpose(pair(x), [2, 0, 1]), tf.reshape(pair(x), [6, 8]), pair(x)[..., 1:5], tf.concat([pair(x), pair(x)], 1), tf.reduce_sum(pair(x), 1), tf.pad(pair(x), [[0, 0], [1, 0], [0, 2]]), pair(x)[:, None], tf.gather(pair(x), [2, 0], axis=1), *tf.unstack(pair(x))], [x], within=2e-5)
add("tf.signal: spectrogram and mel", lambda x: tf.tensordot(tf.abs(tf.signal.stft(x, 64, 16, fft_length=64)), tf.signal.linear_to_mel_weight_matrix(10, 33, 8000, 80., 3800.), 1), [f(2, 400)], open=[(0,)], within=1e-4, named=True)
add("tf.signal: there and back", lambda x: tf.signal.inverse_stft(tf.signal.stft(x, 32, 8), 32, 8, window_fn=tf.signal.inverse_stft_window_fn(8)), [f(2, 160)], within=1e-4, named=True); add("tf.signal: dct", lambda x: [tf.signal.dct(x), tf.signal.mfccs_from_log_mel_spectrograms(x)], [f(2, 5, 16)], within=1e-4)

# recurrent layers as one node
def cell(kind, looks, clip, forget=.7):
    w, b, p = f(3 + 4, 16), f(16), [f(4) for _ in range(3)]; names = ("wci", "wcf", "wco"); kw = dict(w=w, b=b, use_peephole=looks, cell_clip=clip, **dict(zip(names, p)));
    if kind != "BlockLSTMV2": kw["forget_bias"] = forget
    return lambda x, c, h, **more: getattr(R, kind)(x=x, cs_prev=c, h_prev=h, **kw, **more)
for looks in (False, True):
    for clip in (-1., .2):
        c = cell("LSTMBlockCell", looks, clip); add(f"LSTMBlockCell {looks} {clip}", lambda x, a, h, c=c: list(c(x, a, h)), [f(2, 3), f(2, 4), f(2, 4)], open=[(0,), (0,), (0,)], more=[[f(3, 3), f(3, 4), f(3, 4)]], within=1e-5)
        for kind in ("BlockLSTM", "BlockLSTMV2"):
            c = cell(kind, looks, clip); add(f"{kind} {looks} {clip}, everything", lambda x, a, h, c=c: list(c(x, a, h, seq_len_max=np.int64(5))), [f(5, 2, 3), f(2, 4), f(2, 4)], within=1e-5); add(f"{kind} {looks} {clip}, the states", lambda x, a, h, c=c: c(x, a, h, seq_len_max=np.int64(5)).h, [f(5, 2, 3), f(2, 4), f(2, 4)], within=1e-5)
c = cell("BlockLSTM", False, 3.); add("BlockLSTM, fewer steps than there are", lambda n, x, a, h: c(x, a, h, seq_len_max=n).h, [np.int64(3), f(5, 2, 3), f(2, 4), f(2, 4)], open=[(), (0, 1), (0,), (0,)], within=1e-5); add("BlockLSTM, fewer steps than there are, everything", lambda n, x, a, h: (lambda y: [y.cs, y.h, *[v[:n] for v in (y.i, y.f, y.o, y.ci, y.co)]])(c(x, a, h, seq_len_max=n)), [np.int64(3), f(5, 2, 3), f(2, 4), f(2, 4)], open=[(), (0, 1), (0,), (0,)], within=1e-5)
w_ru, w_c, b_ru, b_c = f(7, 8), f(7, 4), f(8), f(4); add("GRUBlockCell", lambda x, h: list(R.GRUBlockCell(x=x, h_prev=h, w_ru=w_ru, w_c=w_c, b_ru=b_ru, b_c=b_c)), [f(2, 3), f(2, 4)], open=[(0,), (0,)], more=[[f(3, 3), f(3, 4)]], within=1e-5)
said = np.zeros((9, 3, 5), np.float32); [said.__setitem__((t, b, c), 2 + .1 * t) for b, text in enumerate(("112204430", "444444444", "012340123")) for t, c in enumerate(map(int, text))]
for merge in (True, False): add(f"CTCGreedyDecoder {merge}", lambda x, n, merge=merge: list(R.CTCGreedyDecoder(inputs=x, sequence_length=n, merge_repeated=merge)), [said + f(9, 3, 5) * .1, np.int32([9, 9, 6])], open=[(0, 1), (0,)]); add(f"CTCGreedyDecoder {merge}, another blank", lambda x, n, merge=merge: list(R.CTCGreedyDecoder(inputs=x, sequence_length=n, merge_repeated=merge, blank_index=0)), [said, np.int32([9, 5, 6])])

# models of Keras, frozen as a program does it: with branches and loops as functions, and as nodes
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
def frozen(name, model, x, more=(), within=0):
    spec = tf.TensorSpec([None, *x.shape[1:]], tf.float32, name="in0"); call = tf.function(lambda in0: model(in0, training=False)).get_concrete_function(spec)
    for lower in (True, False):
        try:
            g = convert_variables_to_constants_v2(call, lower_control_flow=lower); d = g.graph.as_graph_def(); ops = sorted({n.op for part in [d.node, *[fn.node_def for fn in d.library.function]] for n in part} - {"Placeholder", "Const", "Identity"}); of = lambda x: [flat(np.asarray(v)) for v in tf.nest.flatten(g(tf.constant(x)))]
            c = dict(name=f"{name} ({'nodes' if lower else 'functions'})", ops=ops, model=base64.b64encode(d.SerializeToString(deterministic=True)).decode(), inputs=[flat(x)], outputs=of(x), named=[v.name for v in g.outputs])
            if within: c["within"] = within
            if len(more): c["more"] = [dict(inputs=[flat(m)], outputs=of(m)) for m in more]
            cases.append(c)
        except Exception as e: left.append(name); print("LEFT OUT", name, type(e).__name__, str(e).replace("\n", " ")[:260])
tf.keras.utils.set_random_seed(3); L = tf.keras.layers; K = tf.keras.Sequential
frozen("Keras: dense", K([L.Input([6]), L.Dense(8, "relu"), L.LayerNormalization(), L.Dense(3, "softmax")]), f(2, 6), [f(5, 6)])
frozen("Keras: pictures", K([L.Input([12, 12, 3]), L.Conv2D(6, 3, 2, "same"), L.BatchNormalization(), L.ReLU(6), L.DepthwiseConv2D(3, padding="same"), L.MaxPooling2D(), L.UpSampling2D(2, interpolation="bilinear"), L.Conv2DTranspose(4, 3, 2, "same"), L.GlobalAveragePooling2D(), L.Dense(3)]), f(1, 12, 12, 3), [f(2, 12, 12, 3)], within=1e-5)
for n, layer_ in (("LSTM", L.LSTM), ("GRU", L.GRU), ("SimpleRNN", L.SimpleRNN)):
    for all_ in (True, False): frozen(f"Keras: {n}, {'all steps' if all_ else 'the last step'}", K([L.Input([7, 4]), layer_(5, return_sequences=all_)]), f(2, 7, 4), [f(3, 7, 4)], within=1e-5)
frozen("Keras: LSTM both ways", K([L.Input([7, 4]), L.Bidirectional(L.LSTM(5))]), f(2, 7, 4), [f(3, 7, 4)], within=1e-5)
class Attends(tf.keras.Model):
    def __init__(self): super().__init__(); self.a = L.MultiHeadAttention(2, 4); self.n = L.LayerNormalization()
    def call(self, x, training=False): return self.n(x + self.a(x, x, use_causal_mask=True))
attends = Attends(); attends(f(1, 5, 8)); frozen("Keras: attention", attends, f(2, 5, 8), [f(3, 5, 8)], within=1e-5)

def tables(x):          # amounts and sizes that the graph puts together from small tables
    k = tf.constant; two = k([[1, 2], [3, 1]])
    return [tf.pad(x, tf.concat([k([[1, 0]]), k([[0, 2]])], 0)), tf.pad(x, tf.concat([k([[1], [0]]), k([[0], [2]])], 1)), tf.pad(x, tf.concat([k([[1], [0]]), k([[0], [2]])], -1)), tf.pad(x, tf.transpose(k([[1, 0], [0, 2]]))), tf.tile(x, tf.gather(two, 1)), tf.tile(x, tf.gather(two, [1], axis=1)[:, 0]),
            tf.tile(x, tf.gather(two, 1, axis=1)), tf.tile(x, two[:, 1]), tf.tile(x, two[0, ::-1]), tf.reshape(tf.tile(x, two[1]), tf.concat([k([[3]]), k([[-1]])], 1)[0]), tf.cast(tf.concat([k([[1.5, 2.5]]), k([[3.5, 4.5]])], 0), tf.float32) * tf.reduce_sum(x), tf.concat([k([[1.5], [2.5]]), k([[3.5], [4.5]])], 1) + tf.reduce_max(x)]
add("sizes from small tables", tables, [f(2, 3)], within=1e-5); add("sizes from small tables, open sides", tables, [f(2, 3)], open=[(0, 1)], within=1e-5)
add("nodes that only set an order", control, [f(2, 3)])
def deep(x):
    for _ in range(3000): x = R.AddV2(x=x, y=.001)
    return x
add("a chain of 3000 nodes", deep, [f(2)], within=2e-3)
def network(x):
    y = x
    for k, (a, b) in enumerate(((3, 6), (6, 6), (6, 8))): y = R.Relu6(features=R.FusedBatchNormV3(x=R.Conv2D(input=y, filter=f(3, 3, a, b, lo=-.5, hi=.5), strides=[1, 2 if k else 1, 2 if k else 1, 1], padding="SAME"), scale=f(b, lo=.5, hi=1.5), offset=f(b, lo=-.5, hi=.5), mean=f(b, lo=-.5, hi=.5), variance=f(b, lo=.5, hi=2), epsilon=.001, is_training=False)[0])
    y = R.Mean(input=y, axis=[1, 2]); y = R.Reshape(tensor=y, shape=R.Pack(values=[R.StridedSlice(input=R.Shape(input=y), begin=[0], end=[1], strides=[1], shrink_axis_mask=1), 8])); return R.Softmax(logits=R.BiasAdd(value=R.MatMul(a=y, b=f(8, 5)), bias=f(5)))
layer("a small network", network, f(2, 12, 12, 3))

json.dump(cases, open(sys.argv[1], "w"), separators=(",", ":"), allow_nan=False); used = {o for c in cases for o in c["ops"]}
print(len(cases), "cases,", len(left), "left out,", len(used), "operators, TensorFlow", tf.__version__); print("operators:", " ".join(sorted(used)))
