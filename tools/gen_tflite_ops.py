"""gen_tflite_ops.py OUT.json : one small .tflite file per operator and option, with the inputs and what TensorFlow Lite's own interpreter gives (its reference kernels).

The files are put together from the schema, not converted from a TensorFlow graph: the converter rewrites operators, and this way every code and option is really in a file. For MLTestBase.TFLiteOpsTests.
The operators that MediaPipe adds to TensorFlow Lite run in MediaPipe (MEDIAPIPE_PYTHON: a Python with mediapipe, see run_in_mediapipe.py).
Needs: pip install tensorflow-cpu (runs on GitHub's Linux machines in about two minutes).
"""
import base64, json, os, struct, subprocess, sys, tempfile
import flatbuffers, numpy as np, tensorflow as tf
from flatbuffers import flexbuffers
from tensorflow.lite.python import schema_py_generated as fb

O, T, A = fb.BuiltinOperator, fb.TensorType, fb.ActivationFunctionType
TYPES = {np.dtype("float32"): T.FLOAT32, np.dtype("int32"): T.INT32, np.dtype("int64"): T.INT64, np.dtype("bool"): T.BOOL, np.dtype("uint8"): T.UINT8, np.dtype("int8"): T.INT8, np.dtype("int16"): T.INT16, np.dtype("float16"): T.FLOAT16}
CODES = {v: k for k, v in vars(O).items() if isinstance(v, int)}
rng = np.random.default_rng(5); cases = []


class K:                                       # a constant of the file
    def __init__(self, v, dtype=None): self.v = np.asarray(v, dtype)


class Var:                                     # a value the operator keeps: 0 before the first run
    def __init__(self, *shape): self.shape = shape


class P:                                       # an input of a part of the file, by number
    def __init__(self, k): self.k = k


class Part:                                    # a branch, a condition, a body: its inputs as (shape, type), its operators, which results it gives, the shapes of all results
    def __init__(self, inputs, ops, outs, shapes): self.inputs, self.ops, self.outs, self.shapes = inputs, ops, outs, shapes


class Q:                                       # real numbers as the file's integers: (q - zero) * scale; with an axis a scale for each of its places
    def __init__(self, v, scale, zero=0, dtype=np.int8, const=False, axis=0):
        self.scale, self.zero, self.axis, self.const = np.atleast_1d(np.float32(scale)), np.broadcast_to(np.int64(zero), np.atleast_1d(scale).shape), axis, const; v = np.asarray(v)
        s, z = (self.scale[0], self.zero[0]) if len(self.scale) == 1 else [a.reshape([-1 if d == axis else 1 for d in range(v.ndim)]) for a in (self.scale, self.zero)]
        info = np.iinfo(dtype); self.v = np.clip(np.round(v / s) + z, info.min, info.max).astype(dtype)


class Thin:                                    # order: the dimensions as they are stored, those of a block (blocks: dimension, size) behind the tensor's own; kinds: d(ense) or s(parse) for each; grid: scale and zero of integers
    def __init__(self, v, order, kinds, blocks=(), grid=None, numbers=1):
        self.v = v = np.asarray(v); self.grid = grid; r = v.ndim; parts = dict(blocks); shape = []; axes = []
        for d in range(r): shape += [v.shape[d] // parts[d], parts[d]] if d in parts else [v.shape[d]]; axes.append(len(shape) - (2 if d in parts else 1))
        a = v.reshape(shape).transpose([axes[o] if o < r else axes[blocks[o - r][0]] + 1 for o in order]); found = [()]; s = fb.SparsityParametersT(); s.traversalOrder = list(order); s.blockMap = [d for d, _ in blocks] or None; s.dimMetadata = []
        def listed(values): t = {1: fb.Int32VectorT, 2: fb.Uint16VectorT, 3: fb.Uint8VectorT}[numbers](); t.values = np.array(values, {1: np.int32, 2: np.uint16, 3: np.uint8}[numbers]); return t
        for l, kind in enumerate(kinds):
            m = fb.DimensionMetadataT(); m.format = 0 if kind == "d" else 1; n = a.shape[l]
            if kind == "d": m.denseSize = n; found = [p + (i,) for p in found for i in range(n)]
            else:
                segments, places, after = [0], [], []
                for p in found:
                    for i in range(n):
                        if (a[p + (i,)] != 0).any(): places.append(i); after.append(p + (i,))
                    segments.append(len(places))
                found = after; m.arraySegmentsType = m.arrayIndicesType = numbers; m.arraySegments, m.arrayIndices = listed(segments), listed(places)
            s.dimMetadata.append(m)
        self.sparsity = s; self.stored = np.array([a[p] for p in found], v.dtype)


def f(*shape, lo=-3.0, hi=3.0): return (rng.random(shape) * (hi - lo) + lo).astype(np.float32)
def i(*shape, lo=-9, hi=10, t=np.int32): return rng.integers(lo, hi, shape).astype(t)


def options(name, **kw):
    o = getattr(fb, name + "T")()
    for k, v in kw.items():
        assert hasattr(o, k), f"{name} has no {k}: {[x for x in vars(o)]}"
        setattr(o, k, v)
    return getattr(fb.BuiltinOptions, name, None), o


def build(ops, outs, shapes, parts=()):
    """ops: (code, inputs, types of the outputs, options, version); an input is an index of a result, an array (an input of the file), K (a constant), P (in a part) or None. Options: (kind, table), or for operators known by name
    ("custom", name, bytes)."""
    m = fb.ModelT(); m.version = 3; m.description = "one operator"; m.buffers = [fb.BufferT()]; m.operatorCodes = []; m.subgraphs = []; feeds = []
    def graph(name, ops, outs, shapes, given):
        g = fb.SubGraphT(); g.tensors = []; g.operators = []; g.name = name; made = []; index = {}
        def tensor(name, shape, dtype, data=None, variable=False, grid=None):
            t = fb.TensorT(); t.name = name; t.shape = list(shape); t.type = T.RESOURCE if dtype == "resource" else TYPES[np.dtype(dtype)]; t.buffer = 0; t.isVariable = variable
            if data is not None: b = fb.BufferT(); b.data = np.frombuffer(data.tobytes(), np.uint8); m.buffers.append(b); t.buffer = len(m.buffers) - 1
            if grid is not None: q = fb.QuantizationParametersT(); q.scale, q.zeroPoint, q.quantizedDimension = [float(v) for v in grid[0]], [int(v) for v in grid[1]], grid[2]; t.quantization = q
            g.tensors.append(t); return len(g.tensors) - 1
        g.inputs = [tensor(f"given{k}", shape, dtype) for k, (shape, dtype) in enumerate(given)]
        for code, inputs, results, opt, version in ops:
            c = fb.OperatorCodeT(); c.builtinCode = code; c.deprecatedBuiltinCode = min(code, 127); c.version = version; m.operatorCodes.append(c)
            o = fb.OperatorT(); o.opcodeIndex = len(m.operatorCodes) - 1; o.inputs = []; o.outputs = []
            for x in inputs:
                if x is None: o.inputs.append(-1)
                elif isinstance(x, tuple): o.inputs.append(made[x[0]])
                elif isinstance(x, P): o.inputs.append(g.inputs[x.k])
                elif isinstance(x, K): o.inputs.append(tensor(f"k{len(g.tensors)}", x.v.shape, x.v.dtype, x.v))
                elif isinstance(x, Thin): o.inputs.append(tensor(f"k{len(g.tensors)}", x.v.shape, x.v.dtype, x.stored, grid=x.grid)); g.tensors[-1].sparsity = x.sparsity
                elif isinstance(x, Var): o.inputs.append(tensor(f"state{len(g.tensors)}", x.shape, np.float32, variable=True))
                elif isinstance(x, Q) and x.const: o.inputs.append(tensor(f"k{len(g.tensors)}", x.v.shape, x.v.dtype, x.v, grid=(x.scale, x.zero, x.axis)))
                else:
                    v, grid = (x.v, (x.scale, x.zero, x.axis)) if isinstance(x, Q) else (x, None)
                    if id(x) not in index: index[id(x)] = tensor(f"in{len(feeds)}", v.shape, v.dtype, grid=grid); feeds.append(x); g.inputs.append(index[id(x)])
                    o.inputs.append(index[id(x)])
            for dtype in results:
                grid = None if isinstance(dtype, str) else ([dtype[1]], [dtype[2]], 0)          # a type, or type, scale and zero
                k = len(made); made.append(tensor(f"out{k}", shapes[k] if shapes else [], dtype if grid is None else dtype[0], grid=grid)); o.outputs.append(made[-1])
            if opt and opt[0] == "custom": c.customCode, o.customOptions = opt[1], np.frombuffer(opt[2], np.uint8)
            elif opt and opt[0] == "second": o.builtinOptions2Type, o.builtinOptions2 = opt[1:]
            elif opt: o.builtinOptionsType, o.builtinOptions = opt
            g.operators.append(o)
        g.outputs = [g.inputs[k.k] if isinstance(k, P) else made[k] for k in outs]; m.subgraphs.append(g)
    graph("main", ops, outs, shapes, [])
    for k, p in enumerate(parts): graph(f"part{k + 1}", p.ops, p.outs, p.shapes, p.inputs)
    b = flatbuffers.Builder(1024); b.Finish(m.Pack(b), b"TFL3"); return bytes(b.Output()), [x.v if isinstance(x, Q) else x for x in feeds]


flat = lambda a: dict(shape=list(a.shape), type=str(a.dtype), values=[float(str(v)) if a.dtype == np.float32 else int(v) for v in a.ravel()])


def crashes(run):                              # a file that TensorFlow Lite does not survive must not take the other cases with it: first in a process of its own
    sys.stdout.flush(); child = os.fork()
    if child == 0:
        try: run()
        except BaseException: pass
        os._exit(0)
    return os.waitpid(child, 0)[1]


def case(name, ops, outs=None, within=0, parts=(), again=0, feed=None, sizes=None):          # sizes: of the results, where TensorFlow Lite reads them before it knows them
    types = [t for o in ops for t in o[2]]; outs = list(range(len(types))) if outs is None else outs; every = [k for k, t in enumerate(types) if t != "resource"]
    kinds = tf.lite.experimental.OpResolverType; resolver = kinds.BUILTIN_REF if ops[0][0] != O.LOCAL_RESPONSE_NORMALIZATION else kinds.BUILTIN_WITHOUT_DEFAULT_DELEGATES      # whose reference kernel leaves out the last channel it should look at; the one everybody runs does not
    try:
        def run(data, *all_feeds):              # one interpreter for all runs: what it keeps in its variables is part of the answer
            nonlocal resolver
            try: it = tf.lite.Interpreter(model_content=data, experimental_op_resolver_type=resolver, experimental_preserve_all_tensors=True)
            except ValueError as e:                                             # a few operators have no reference kernel
                if "find op" not in str(e): raise
                resolver = kinds.BUILTIN_WITHOUT_DEFAULT_DELEGATES; it = tf.lite.Interpreter(model_content=data, experimental_op_resolver_type=resolver, experimental_preserve_all_tensors=True)
            it.allocate_tensors()
            every = []
            for feeds in all_feeds:
                for d, x in zip(it.get_input_details(), feeds): it.set_tensor(d["index"], x)
                it.invoke(); every.append([np.array(it.get_tensor(d["index"])) for d in it.get_output_details()])
            return every
        data, feeds = build(ops, every, sizes, parts); died = crashes(lambda: run(data, feeds))
        if died: print("LEFT OUT", name, "TensorFlow Lite died of it, signal", died & 127); return
        shapes = dict(zip(every, [g.shape for g in run(data, feeds)[0]]))          # once to learn the shapes, which a real file states
        data, feeds = build(ops, outs, [shapes.get(k, []) for k in range(len(types))], parts)
        runs = [feeds] + [[feed(k) if feed else (rng.random(x.shape) * 4 - 2).astype(x.dtype) if x.dtype == np.float32 else rng.integers(-60, 60, x.shape).astype(x.dtype) for x in feeds] for k in range(again)]; answers = run(data, *runs); got = answers[0]
    except Exception as e:
        print("LEFT OUT", name, str(e).replace("\n", " ")[:300]); return
    if any(not np.isfinite(g).all() for g in got): print("NOT FINITE", name)
    cases.append(dict(name=name, ops=[CODES[o[0]] for o in ops], model=base64.b64encode(data).decode(), inputs=[flat(np.asarray(x)) for x in feeds], outputs=[flat(np.asarray(g)) for g in got], **(dict(within=within) if within else {}),
                      **(dict(more=[dict(inputs=[flat(np.asarray(x)) for x in r], outputs=[flat(np.asarray(g)) for g in a]) for r, a in zip(runs[1:], answers[1:])]) if again else {})))


def one(name, code, inputs, opt=None, out=("float32",), version=1, within=0, **more): case(name, [(code, inputs, out, opt, version)], within=within, **more)


F, I, L, B = "float32", "int32", "int64", "bool"
x = f(2, 3, 4)
# -- one input, no options
for n, v in dict(ABS=x, CEIL=x, COS=x, ELU=x, EXP=x, FLOOR=x, HARD_SWISH=f(2, 3, 4, lo=-6, hi=6), LOG=f(2, 3, 4, lo=.1, hi=5), LOGISTIC=x, NEG=x, RELU=x, RELU6=f(2, 3, 4, lo=-4, hi=12), RELU_N1_TO_1=x, RELU_0_TO_1=x,
                 ROUND=np.float32([[-2.5, -1.5, -.5, .5, 1.5, 2.5, .4, -.6]]), RSQRT=f(2, 3, lo=.1, hi=5), SIN=x, SQRT=f(2, 3, lo=0, hi=5), SQUARE=x, TANH=x, SIGN=np.float32([-2, 0, 3])).items(): one(n, getattr(O, n), [v])
one("LOG_SOFTMAX", O.LOG_SOFTMAX, [x]); one("SOFTMAX", O.SOFTMAX, [x], options("SoftmaxOptions", beta=1.0)); one("SOFTMAX beta", O.SOFTMAX, [x], options("SoftmaxOptions", beta=0.5))
one("LEAKY_RELU", O.LEAKY_RELU, [x], options("LeakyReluOptions", alpha=0.3)); one("GELU", O.GELU, [x], options("GeluOptions", approximate=False)); one("GELU tanh", O.GELU, [x], options("GeluOptions", approximate=True))
one("PRELU", O.PRELU, [f(1, 2, 3, 4), K(f(1, 1, 4))]); one("L2_NORMALIZATION", O.L2_NORMALIZATION, [f(2, 3, 5)], options("L2NormOptions"))
one("LOGICAL_NOT", O.LOGICAL_NOT, [i(6, lo=0, hi=2, t=bool)], options("LogicalNotOptions"), (B,)); one("ZEROS_LIKE", O.ZEROS_LIKE, [x]); one("ABS int", O.ABS, [i(5)], None, (I,)); one("NEG int", O.NEG, [i(5)], None, (I,))
one("LOCAL_RESPONSE_NORMALIZATION", O.LOCAL_RESPONSE_NORMALIZATION, [f(1, 2, 3, 7)], options("LocalResponseNormalizationOptions", radius=2, bias=1.5, alpha=0.2, beta=0.75))
one("FAKE_QUANT", O.FAKE_QUANT, [f(2, 5, lo=-4, hi=4)], options("FakeQuantOptions", min=-2.0, max=3.0, numBits=8, narrowRange=False))
# -- two inputs, broadcasting, activations
for n in ("ADD", "SUB", "MUL", "DIV"):
    o = {"ADD": "Add", "SUB": "Sub", "MUL": "Mul", "DIV": "Div"}[n] + "Options"; a = f(2, 3, 4); b = f(2, 3, 4, lo=.5, hi=3)
    one(n, getattr(O, n), [a, b], options(o)); one(n + " broadcast", getattr(O, n), [a, K(f(3, 1, lo=.5, hi=3))], options(o)); one(n + " int", getattr(O, n), [i(3, 4), i(3, 4, lo=1)], options(o), (I,))
    for act in ("RELU", "RELU6", "RELU_N1_TO_1"): one(f"{n} {act}", getattr(O, n), [a * 3, b], options(o, fusedActivationFunction=getattr(A, act)))
one("FLOOR_DIV", O.FLOOR_DIV, [f(3, 4), f(4, lo=.5, hi=2)], options("FloorDivOptions")); one("FLOOR_DIV int", O.FLOOR_DIV, [i(8, 8, lo=-90, hi=90), K(np.int32([1, 2, 3, 7, 41, -3, -7, 47]))], options("FloorDivOptions"), (I,))
one("FLOOR_MOD", O.FLOOR_MOD, [f(3, 4), f(4, lo=.5, hi=2)], options("FloorModOptions")); one("FLOOR_MOD int", O.FLOOR_MOD, [i(8, 8, lo=-90, hi=90), K(np.int32([1, 2, 3, 7, 41, -3, -7, 47]))], options("FloorModOptions"), (I,))
one("SQUARED_DIFFERENCE", O.SQUARED_DIFFERENCE, [f(2, 3, 4), f(3, 1)], options("SquaredDifferenceOptions")); one("POW", O.POW, [f(2, 4, lo=.1), f(4)], options("PowOptions")); one("ATAN2", O.ATAN2, [f(9), f(9)])
one("MAXIMUM", O.MAXIMUM, [f(2, 3), f(3)], options("MaximumMinimumOptions")); one("MINIMUM", O.MINIMUM, [f(2, 3), f(3)], options("MaximumMinimumOptions"))
for n in ("LESS", "LESS_EQUAL", "GREATER", "GREATER_EQUAL", "EQUAL", "NOT_EQUAL"): one(n, getattr(O, n), [i(4, 6, lo=0, hi=3), i(6, lo=0, hi=3)], None, (B,))
for n in ("LOGICAL_AND", "LOGICAL_OR"): one(n, getattr(O, n), [i(4, 6, lo=0, hi=2, t=bool), i(6, lo=0, hi=2, t=bool)], None, (B,))
one("ADD_N", O.ADD_N, [f(2, 3), f(2, 3), f(2, 3)], options("AddNOptions"))
one("SELECT", O.SELECT, [i(3, 4, lo=0, hi=2, t=bool), f(3, 4), f(3, 4)]); one("SELECT rows", O.SELECT, [np.array([True, False, True]), f(3, 4), f(3, 4)]); one("SELECT_V2", O.SELECT_V2, [i(3, 1, lo=0, hi=2, t=bool), f(1, 4), f(2, 3, 4)])
# -- convolutions and pools
def conv(**kw): return options("Conv2DOptions", **{**dict(padding=fb.Padding.SAME, strideW=1, strideH=1, dilationWFactor=1, dilationHFactor=1), **kw})
def dconv(**kw): return options("DepthwiseConv2DOptions", **{**dict(padding=fb.Padding.SAME, strideW=1, strideH=1, depthMultiplier=1, dilationWFactor=1, dilationHFactor=1), **kw})
img = f(2, 7, 6, 3)
one("CONV_2D", O.CONV_2D, [img, K(f(5, 3, 3, 3)), K(f(5))], conv()); one("CONV_2D stride 2", O.CONV_2D, [img, K(f(5, 3, 2, 3)), K(f(5))], conv(strideW=2, strideH=2)); one("CONV_2D valid relu6", O.CONV_2D, [img, K(f(5, 3, 3, 3)), K(f(5))], conv(padding=fb.Padding.VALID, fusedActivationFunction=A.RELU6))
one("CONV_2D dilated", O.CONV_2D, [img, K(f(4, 3, 3, 3)), K(f(4))], conv(dilationWFactor=2, dilationHFactor=2)); one("CONV_2D strides differ", O.CONV_2D, [img, K(f(4, 3, 3, 3)), K(f(4))], conv(strideW=1, strideH=2)); one("CONV_2D no bias", O.CONV_2D, [img, K(f(4, 1, 1, 3))], conv())
one("CONV_2D RELU_N1_TO_1", O.CONV_2D, [img, K(f(5, 3, 3, 3)), K(f(5))], conv(fusedActivationFunction=A.RELU_N1_TO_1)); one("CONV_2D groups", O.CONV_2D, [f(1, 5, 5, 4), K(f(6, 3, 3, 2)), K(f(6))], conv())
one("DEPTHWISE_CONV_2D", O.DEPTHWISE_CONV_2D, [img, K(f(1, 3, 3, 3)), K(f(3))], dconv()); one("DEPTHWISE_CONV_2D stride 2 relu", O.DEPTHWISE_CONV_2D, [img, K(f(1, 3, 3, 3)), K(f(3))], dconv(strideW=2, strideH=2, fusedActivationFunction=A.RELU))
one("DEPTHWISE_CONV_2D multiplier 2", O.DEPTHWISE_CONV_2D, [img, K(f(1, 3, 3, 6)), K(f(6))], dconv(depthMultiplier=2)); one("DEPTHWISE_CONV_2D dilated valid", O.DEPTHWISE_CONV_2D, [img, K(f(1, 3, 2, 3)), K(f(3))], dconv(padding=fb.Padding.VALID, dilationWFactor=2, dilationHFactor=2))
def pool(**kw): return options("Pool2DOptions", **{**dict(padding=fb.Padding.SAME, strideW=2, strideH=2, filterWidth=3, filterHeight=2), **kw})
for n in ("AVERAGE_POOL_2D", "MAX_POOL_2D", "L2_POOL_2D"):
    one(n, getattr(O, n), [img], pool()); one(n + " valid", getattr(O, n), [img], pool(padding=fb.Padding.VALID, strideW=1)); one(n + " relu", getattr(O, n), [img], pool(fusedActivationFunction=A.RELU))
for p, s in ((fb.Padding.SAME, (1, 8, 6, 4)), (fb.Padding.VALID, (1, 9, 7, 4))):
    v = "" if p == fb.Padding.SAME else " valid"; w = K(f(4, 3, 3, 2)); y = f(1, 4, 3, 2); o = options("TransposeConvOptions", padding=p, strideW=2, strideH=2)
    one("TRANSPOSE_CONV" + v, O.TRANSPOSE_CONV, [K(np.int32(s)), w, y], o); one("TRANSPOSE_CONV bias" + v, O.TRANSPOSE_CONV, [K(np.int32(s)), w, y, K(f(4))], o, version=3)
one("CONV_3D", O.CONV_3D, [f(1, 4, 5, 4, 2), K(f(3, 2, 3, 2, 3)), K(f(3))], options("Conv3DOptions", padding=fb.Padding.SAME, strideD=1, strideW=1, strideH=2, dilationDFactor=1, dilationWFactor=1, dilationHFactor=1))
for n, o, t in (("RESIZE_BILINEAR", "ResizeBilinearOptions", (5, 9)), ("RESIZE_NEAREST_NEIGHBOR", "ResizeNearestNeighborOptions", (5, 9))):
    for a, h in ((False, False), (True, False), (False, True)):
        for size in (t, (2, 3)): one(f"{n} {size} align {a} half {h}", getattr(O, n), [f(1, 3, 4, 2), K(np.int32(size))], options(o, alignCorners=a, halfPixelCenters=h))
# -- matrices
one("FULLY_CONNECTED", O.FULLY_CONNECTED, [f(3, 5), K(f(4, 5)), K(f(4))], options("FullyConnectedOptions")); one("FULLY_CONNECTED relu", O.FULLY_CONNECTED, [f(3, 5), K(f(4, 5)), K(f(4))], options("FullyConnectedOptions", fusedActivationFunction=A.RELU))
one("FULLY_CONNECTED square", O.FULLY_CONNECTED, [f(3, 5), K(f(5, 5)), None], options("FullyConnectedOptions")); one("FULLY_CONNECTED flattens", O.FULLY_CONNECTED, [f(2, 1, 2, 3), K(f(4, 6)), K(f(4))], options("FullyConnectedOptions"))
one("FULLY_CONNECTED keeps dims", O.FULLY_CONNECTED, [f(2, 3, 5), K(f(4, 5)), K(f(4))], options("FullyConnectedOptions", keepNumDims=True), version=2)
for a in (False, True):
    for b in (False, True): one(f"BATCH_MATMUL {a} {b}", O.BATCH_MATMUL, [f(2, 4, 3) if a else f(2, 3, 4), f(2, 5, 4) if b else f(2, 4, 5)], options("BatchMatMulOptions", adjX=a, adjY=b))
one("EMBEDDING_LOOKUP", O.EMBEDDING_LOOKUP, [np.int32([2, 0, 3, 3]), K(f(4, 3))])
# -- shapes
one("CONCATENATION", O.CONCATENATION, [f(2, 3), f(2, 2), f(2, 1)], options("ConcatenationOptions", axis=1)); one("CONCATENATION axis -1 relu", O.CONCATENATION, [f(2, 3), f(2, 2)], options("ConcatenationOptions", axis=-1, fusedActivationFunction=A.RELU))
one("RESHAPE", O.RESHAPE, [x, K(np.int32([4, -1]))], options("ReshapeOptions", newShape=[4, 6])); one("RESHAPE option", O.RESHAPE, [x], options("ReshapeOptions", newShape=[6, 4])); one("SQUEEZE", O.SQUEEZE, [f(1, 3, 1, 4)], options("SqueezeOptions", squeezeDims=[2])); one("SQUEEZE all", O.SQUEEZE, [f(1, 3, 1, 4)], options("SqueezeOptions", squeezeDims=[]))
one("EXPAND_DIMS", O.EXPAND_DIMS, [x, K(np.int32(1))], options("ExpandDimsOptions")); one("EXPAND_DIMS -1", O.EXPAND_DIMS, [x, K(np.int32([-1]))], options("ExpandDimsOptions")); one("TRANSPOSE", O.TRANSPOSE, [x, K(np.int32([2, 0, 1]))], options("TransposeOptions"))
one("PACK", O.PACK, [f(2, 3), f(2, 3)], options("PackOptions", valuesCount=2, axis=1)); one("PACK -1", O.PACK, [f(2, 3), f(2, 3)], options("PackOptions", valuesCount=2, axis=-1)); one("UNPACK", O.UNPACK, [f(2, 3, 4)], options("UnpackOptions", num=3, axis=1), (F, F, F)); one("UNPACK -1", O.UNPACK, [f(2, 2)], options("UnpackOptions", num=2, axis=-1), (F, F))
one("SPLIT", O.SPLIT, [K(np.int32(1)), f(2, 6)], options("SplitOptions", numSplits=3), (F, F, F)); one("SPLIT 0", O.SPLIT, [K(np.int32(0)), f(4, 3)], options("SplitOptions", numSplits=2), (F, F)); one("SPLIT_V", O.SPLIT_V, [f(2, 6), K(np.int32([1, -1, 2])), K(np.int32(1))], options("SplitVOptions", numSplits=3), (F, F, F))
one("SLICE", O.SLICE, [f(4, 5), K(np.int32([1, 2])), K(np.int32([2, -1]))], options("SliceOptions")); one("TILE", O.TILE, [f(2, 3), K(np.int32([2, 2]))], options("TileOptions"))
def ss(**kw): return options("StridedSliceOptions", **{**dict(beginMask=0, endMask=0, ellipsisMask=0, newAxisMask=0, shrinkAxisMask=0), **kw})
def sl(name, v, b, e, s, version=1, **kw): one("STRIDED_SLICE " + name, O.STRIDED_SLICE, [v, K(np.int32(b)), K(np.int32(e)), K(np.int32(s))], ss(**kw), version=version)
sl("plain", f(4, 6), [1, 0], [3, 6], [1, 2]); sl("negative", f(4, 6), [-1, 5], [0, -7], [-1, -2]); sl("masks", f(4, 6), [3, 2], [1, 4], [1, 1], beginMask=1, endMask=2); sl("shrink", f(4, 6), [1, 0], [2, 6], [1, 1], shrinkAxisMask=1); sl("shrink -1", f(4, 6), [0, -1], [0, 0], [1, 1], beginMask=1, endMask=1, shrinkAxisMask=2)
sl("fewer axes", f(3, 4, 2), [1], [3], [1]); sl("ellipsis", f(3, 4, 5), [0, 1], [0, 3], [1, 1], version=5, ellipsisMask=1); sl("new axis", f(3, 4), [0, 1], [0, 3], [1, 1], version=5, newAxisMask=1); sl("beyond the end", f(3, 4), [0, 1], [99, 99], [1, 1])
one("PAD", O.PAD, [f(1, 3, 2), K(np.int32([[0, 0], [1, 2], [0, 1]]))], options("PadOptions")); one("PADV2", O.PADV2, [f(3, 2), K(np.int32([[1, 2], [0, 1]])), K(np.float32(7))], options("PadV2Options")); one("PAD one axis", O.PAD, [f(4), K(np.int32([[1, 2]]))], options("PadOptions"))
one("MIRROR_PAD reflect", O.MIRROR_PAD, [f(3, 4), K(np.int32([[1, 2], [2, 1]]))], options("MirrorPadOptions", mode=0)); one("MIRROR_PAD symmetric", O.MIRROR_PAD, [f(3, 4), K(np.int32([[1, 2], [2, 1]]))], options("MirrorPadOptions", mode=1))
one("DEPTH_TO_SPACE", O.DEPTH_TO_SPACE, [f(1, 2, 3, 8)], options("DepthToSpaceOptions", blockSize=2)); one("SPACE_TO_DEPTH", O.SPACE_TO_DEPTH, [f(1, 4, 6, 2)], options("SpaceToDepthOptions", blockSize=2))
one("SPACE_TO_BATCH_ND", O.SPACE_TO_BATCH_ND, [f(1, 5, 4, 2), K(np.int32([3, 2])), K(np.int32([[1, 0], [2, 0]]))], options("SpaceToBatchNDOptions")); one("BATCH_TO_SPACE_ND", O.BATCH_TO_SPACE_ND, [f(6, 2, 3, 2), K(np.int32([3, 2])), K(np.int32([[1, 0], [2, 1]]))], options("BatchToSpaceNDOptions"))
one("REVERSE_V2", O.REVERSE_V2, [f(2, 3, 4), K(np.int32([1]))], options("ReverseV2Options")); one("REVERSE_SEQUENCE", O.REVERSE_SEQUENCE, [f(3, 5, 2), K(np.int32([1, 5, 3]))], options("ReverseSequenceOptions", seqDim=1, batchDim=0))
one("SHAPE", O.SHAPE, [x], options("ShapeOptions", outType=T.INT32), (I,)); one("RANK", O.RANK, [x], options("RankOptions"), (I,)); one("FILL", O.FILL, [K(np.int32([2, 3])), K(np.float32(1.5))], options("FillOptions")); one("RANGE", O.RANGE, [K(np.int32(2)), K(np.int32(11)), K(np.int32(3))], options("RangeOptions"), (I,))
one("RANGE float", O.RANGE, [K(np.float32(0)), K(np.float32(1)), K(np.float32(.3))], options("RangeOptions")); one("CAST to int", O.CAST, [f(9)], options("CastOptions", inDataType=T.FLOAT32, outDataType=T.INT32), (I,)); one("CAST to bool", O.CAST, [np.float32([0, .5, -1, 2])], options("CastOptions", inDataType=T.FLOAT32, outDataType=T.BOOL), (B,)); one("CAST to float", O.CAST, [i(5)], options("CastOptions", inDataType=T.INT32, outDataType=T.FLOAT32))
one("MATRIX_DIAG", O.MATRIX_DIAG, [f(2, 3)], options("MatrixDiagOptions")); one("MATRIX_SET_DIAG", O.MATRIX_SET_DIAG, [f(2, 3, 4), f(2, 3)], options("MatrixSetDiagOptions"))
# -- gathering, reducing, sorting
one("GATHER", O.GATHER, [f(4, 3), np.int32([3, 0, 0])], options("GatherOptions", axis=0)); one("GATHER axis 1", O.GATHER, [f(2, 4, 3), K(np.int32([[3, 0], [1, 2]]))], options("GatherOptions", axis=1)); one("GATHER batch", O.GATHER, [f(2, 4, 3), np.int32([[3, 0], [1, 2]])], options("GatherOptions", axis=1, batchDims=1))
one("GATHER_ND", O.GATHER_ND, [f(3, 4, 2), np.int32([[0, 1], [2, 3]])], options("GatherNdOptions")); one("SCATTER_ND", O.SCATTER_ND, [np.int32([[1], [3], [1]]), f(3, 2), K(np.int32([5, 2]))], options("ScatterNdOptions"))
one("SPARSE_TO_DENSE", O.SPARSE_TO_DENSE, [np.int32([[0, 1], [2, 0]]), K(np.int32([3, 4])), f(2), K(np.float32(-1))], options("SparseToDenseOptions")); one("SEGMENT_SUM", O.SEGMENT_SUM, [f(4, 3), K(np.int32([0, 0, 1, 2]))], options("SegmentSumOptions"))
one("ONE_HOT", O.ONE_HOT, [np.int32([[0, 2], [3, -1]]), K(np.int32(4)), K(np.float32(5)), K(np.float32(-2))], options("OneHotOptions", axis=-1)); one("ONE_HOT axis 0", O.ONE_HOT, [np.int32([0, 2, 1]), K(np.int32(4)), K(np.float32(1)), K(np.float32(0))], options("OneHotOptions", axis=0))
for n in ("MEAN", "SUM", "REDUCE_PROD", "REDUCE_MAX", "REDUCE_MIN"):
    for axes, keep in (([1, 2], True), ([1, 2], False), ([-1], False)): one(f"{n} {axes} keep {keep}", getattr(O, n), [f(2, 3, 4, 2), K(np.int32(axes))], options("ReducerOptions", keepDims=keep))
one("REDUCE_ANY", O.REDUCE_ANY, [i(3, 4, lo=0, hi=2, t=bool), K(np.int32([1]))], options("ReducerOptions", keepDims=False), (B,)); one("REDUCE_ALL", O.REDUCE_ALL, [i(3, 4, lo=0, hi=2, t=bool) | np.array([[True], [False], [False]]), K(np.int32([1]))], options("ReducerOptions", keepDims=False), (B,))
one("ARG_MAX", O.ARG_MAX, [f(3, 5), K(np.int32(1))], options("ArgMaxOptions", outputType=T.INT32), (I,)); one("ARG_MAX 0", O.ARG_MAX, [f(3, 5), K(np.int32([0]))], options("ArgMaxOptions", outputType=T.INT64), (L,)); one("ARG_MIN", O.ARG_MIN, [f(3, 5), K(np.int32(-1))], options("ArgMinOptions", outputType=T.INT32), (I,))
one("TOPK_V2", O.TOPK_V2, [f(3, 7), K(np.int32(3))], options("TopKV2Options"), (F, I)); one("WHERE", O.WHERE, [i(3, 4, lo=0, hi=2, t=bool)], options("WhereOptions"), (L,)); one("UNIQUE", O.UNIQUE, [np.float32([3, 1, 3, 2, 1])], options("UniqueOptions", idxOutType=T.INT32), (F, I))
for e, r in ((False, False), (True, False), (False, True), (True, True)): one(f"CUMSUM exclusive {e} reverse {r}", O.CUMSUM, [f(2, 5), K(np.int32(1))], options("CumsumOptions", exclusive=e, reverse=r))
boxes = np.float32([[0, 0, 1, 1], [0, .1, 1, 1.1], [0, 2, 1, 3], [0, 2.05, 1, 3], [5, 5, 6, 6]]); scores = np.float32([.9, .75, .6, .95, .3])
one("NON_MAX_SUPPRESSION_V4", O.NON_MAX_SUPPRESSION_V4, [boxes, scores, K(np.int32(4)), K(np.float32(.5)), K(np.float32(.4))], options("NonMaxSuppressionV4Options"), (I, I)); one("NON_MAX_SUPPRESSION_V5", O.NON_MAX_SUPPRESSION_V5, [boxes, scores, K(np.int32(4)), K(np.float32(.5)), K(np.float32(.4)), K(np.float32(0))], options("NonMaxSuppressionV5Options"), (I, F, I))
# -- several operators: what one gives is what the next reads
case("HARD_SWISH behind a convolution", [(O.CONV_2D, [img, K(f(4, 3, 3, 3)), K(f(4))], (F,), conv(), 1), (O.HARD_SWISH, [(0,)], (F,), None, 1), (O.MEAN, [(1,), K(np.int32([1, 2]))], (F,), options("ReducerOptions", keepDims=False), 1)], [2])

# -- the rarer ones
one("BROADCAST_TO v2", O.BROADCAST_TO, [f(3, 1), K(np.int32([2, 3, 4]))], None, version=2); one("BROADCAST_ARGS", O.BROADCAST_ARGS, [np.int32([3, 1]), np.int32([2, 1, 4])], None, (I,)); one("BUCKETIZE", O.BUCKETIZE, [np.float32([-1, 0, .5, 3, 9])], options("BucketizeOptions", boundaries=[0., 1., 3.]), (I,))
one("BITWISE_XOR", O.BITWISE_XOR, [i(3, 4), i(4)], options("BitwiseXorOptions"), (I,)); one("RIGHT_SHIFT", O.RIGHT_SHIFT, [i(3, 4, lo=-900, hi=900), i(4, lo=0, hi=6)], options("RightShiftOptions"), (I,)); one("BITCAST", O.BITCAST, [np.float32([1, -2, .5, 0])], options("BitcastOptions"), (I,))
for n, st in (("inside", [1, 2]), ("too far", [3, 9]), ("before the start", [-2, 0])): one("DYNAMIC_UPDATE_SLICE " + n, O.DYNAMIC_UPDATE_SLICE, [f(4, 6), f(2, 3), np.int32(st)], options("DynamicUpdateSliceOptions"))
one("DYNAMIC_UPDATE_SLICE rows", O.DYNAMIC_UPDATE_SLICE, [f(1, 5, 2, 3), f(1, 1, 2, 3), np.int32([0, 3, 0, 0])], options("DynamicUpdateSliceOptions"))
for n in ("SUM", "PROD", "MAX", "MIN"):
    t = f"UNSORTED_SEGMENT_{n}"; o = options("UnsortedSegment" + n.capitalize() + "Options"); one(t, getattr(O, t), [f(5, 3), K(np.int32([2, 0, 2, -1, 0])), K(np.int32(4))], o); one(t + " int", getattr(O, t), [i(4), K(np.int32([1, 0, 1, 1])), K(np.int32(2))], o, (I,))
one("DILATE", O.DILATE, [f(3, 2), K(np.int32([2, 3])), K(np.float32(-1))], options("DilateOptions") if getattr(fb.BuiltinOptions, "DilateOptions", None) else None)
one("STRIDED_SLICE known by the run", O.STRIDED_SLICE, [f(4, 6), np.int32([1, -1]), np.int32([3, 0]), K(np.int32([1, 1]))], ss(shrinkAxisMask=2)); one("SLICE known by the run", O.SLICE, [f(4, 5), np.int32([1, 2]), np.int32([2, -1])], options("SliceOptions")); one("PAD known by the run", O.PAD, [f(3, 2), np.int32([[1, 2], [0, 1]])], options("PadOptions"))
one("GATHER one place", O.GATHER, [f(4, 3), np.int32([2])], options("GatherOptions", axis=0)); one("GATHER scalar", O.GATHER, [f(4, 3), K(np.int32(2))], options("GatherOptions", axis=0)); one("MEAN int", O.MEAN, [i(3, 4), K(np.int32([1]))], options("ReducerOptions", keepDims=False), (I,)); one("TRANSPOSE_CONV relu", O.TRANSPOSE_CONV, [K(np.int32((1, 8, 6, 4))), K(f(4, 3, 3, 2)), f(1, 4, 3, 2), K(f(4))], options("TransposeConvOptions", padding=fb.Padding.SAME, strideW=2, strideH=2, fusedActivationFunction=A.RELU), version=4)
# -- quantized: the results of integer arithmetic, which ours may miss by one step
for t, z in (("int8", -5), ("uint8", 120)):
    a = Q(f(2, 7, 6, 3), .025, z, t); k = Q(f(5, 3, 3, 3, lo=-1, hi=1), .008, 0 if t == "int8" else 128, t, True); b = Q(f(5, lo=-1), .025 * .008, 0, "int32", True); q = lambda s, z0=z: ((t, s, z0),)
    if t == "int8": sc = np.linspace(.002, .009, 5); k = Q(f(5, 3, 3, 3, lo=-1, hi=1) * np.linspace(.2, 1, 5).reshape(5, 1, 1, 1).astype(np.float32), sc, 0, t, True); b = Q(f(5, lo=-1), .025 * sc, 0, "int32", True)
    one(f"CONV_2D {t}", O.CONV_2D, [a, k, b], conv(), q(.15), 3, 1); one(f"CONV_2D {t} the range is a RELU6", O.CONV_2D, [a, k, b], conv(), q(6 / 255, -128 if t == "int8" else 0), 3, 1); one(f"CONV_2D {t} relu", O.CONV_2D, [a, k, b], conv(fusedActivationFunction=A.RELU, strideW=2, strideH=2), q(.1), 3, 1)
    d = Q(f(1, 3, 3, 3, lo=-1, hi=1), .008, 0 if t == "int8" else 128, t, True); db = Q(f(3, lo=-1), .025 * .008, 0, "int32", True)
    if t == "int8": sc = np.float32([.003, .008, .005]); d = Q(f(1, 3, 3, 3, lo=-1, hi=1) * np.float32([.3, 1, .6]), sc, 0, t, True, 3); db = Q(f(3, lo=-1), .025 * sc, 0, "int32", True)
    one(f"DEPTHWISE_CONV_2D {t}", O.DEPTHWISE_CONV_2D, [a, d, db], dconv(), q(.06), 3, 1)
    one(f"FULLY_CONNECTED {t}", O.FULLY_CONNECTED, [Q(f(3, 5), .025, z, t), Q(f(4, 5, lo=-1, hi=1), .008, 0 if t == "int8" else 128, t, True), Q(f(4), .025 * .008, 0, "int32", True)], options("FullyConnectedOptions"), q(.07), 4, 1)
    x1, x2 = Q(f(2, 3, 4), .025, z, t), Q(f(2, 3, 4), .03, z + 3, t)
    for n, s1 in (("ADD", .05), ("SUB", .05), ("MUL", .08)): one(f"{n} {t}", getattr(O, n), [x1, x2], options(n.capitalize() + "Options"), q(s1), 2, 1)
    one(f"AVERAGE_POOL_2D {t}", O.AVERAGE_POOL_2D, [a], pool(), q(.025), 2, 1); one(f"MAX_POOL_2D {t}", O.MAX_POOL_2D, [a], pool(), q(.025), 2); one(f"CONCATENATION {t}", O.CONCATENATION, [x1, Q(f(2, 3, 1), .025, z, t)], options("ConcatenationOptions", axis=2), q(.025), 2)
    low = -128 if t == "int8" else 0; one(f"SOFTMAX {t}", O.SOFTMAX, [x1], options("SoftmaxOptions", beta=1.0), q(1 / 256, low), 2, 1); one(f"LOGISTIC {t}", O.LOGISTIC, [x1], None, q(1 / 256, low), 2, 1); one(f"TANH {t}", O.TANH, [x1], None, q(1 / 128, 0 if t == "int8" else 128), 2, 1)
    one(f"MEAN {t}", O.MEAN, [a, K(np.int32([1, 2]))], options("ReducerOptions", keepDims=True), q(.01), 2, 1); one(f"RESHAPE {t}", O.RESHAPE, [x1, K(np.int32([4, 6]))], options("ReshapeOptions", newShape=[4, 6]), q(.025)); one(f"PAD {t}", O.PAD, [x1, K(np.int32([[0, 0], [1, 1], [0, 2]]))], options("PadOptions"), q(.025), 2)
    one(f"DEQUANTIZE {t}", O.DEQUANTIZE, [x1], options("DequantizeOptions"), ("float32",), 2); one(f"QUANTIZE {t}", O.QUANTIZE, [f(2, 9, lo=-5, hi=5)], options("QuantizeOptions"), q(.025), 2); one(f"QUANTIZE {t} again", O.QUANTIZE, [x1], options("QuantizeOptions"), q(.04), 2, 1); one(f"RESIZE_BILINEAR {t}", O.RESIZE_BILINEAR, [a, K(np.int32([9, 11]))], options("ResizeBilinearOptions"), q(.025), 3, 1)
    case(f"three {t}", [(O.CONV_2D, [a, k, b], ((t, .1, z),), conv(fusedActivationFunction=A.RELU6), 3), (O.AVERAGE_POOL_2D, [(0,)], ((t, .1, z),), pool(), 2), (O.DEQUANTIZE, [(1,)], (F,), options("DequantizeOptions"), 2)], [2], within=.2)
one("DEQUANTIZE float16", O.DEQUANTIZE, [K(f(3, 4).astype(np.float16))], options("DequantizeOptions"), version=3); case("weights as float16", [(O.DEQUANTIZE, [K(f(4, 5).astype(np.float16))], (F,), options("DequantizeOptions"), 3), (O.FULLY_CONNECTED, [f(3, 5), (0,), K(f(4))], (F,), options("FullyConnectedOptions"), 1)], [1])

one("DEPTHWISE_CONV_2D one channel multiplier 4", O.DEPTHWISE_CONV_2D, [f(2, 9, 7, 1), K(f(1, 5, 3, 4)), K(f(4))], dconv(depthMultiplier=4, strideW=2, strideH=2)); one("DEPTHWISE_CONV_2D multiplier 2 dilated relu6", O.DEPTHWISE_CONV_2D, [f(2, 9, 7, 3), K(f(1, 3, 3, 6)), K(f(6))], dconv(depthMultiplier=2, dilationWFactor=2, dilationHFactor=3, fusedActivationFunction=A.RELU6))
one("DEPTHWISE_CONV_2D dilated", O.DEPTHWISE_CONV_2D, [f(1, 9, 8, 3), K(f(1, 3, 3, 3)), K(f(3))], dconv(dilationWFactor=2, dilationHFactor=2)); one("CONV_2D dilated relu valid", O.CONV_2D, [f(1, 9, 8, 3), K(f(4, 3, 3, 3)), K(f(4))], conv(padding=fb.Padding.VALID, dilationWFactor=2, dilationHFactor=3, fusedActivationFunction=A.RELU))
# -- recurrent layers
def lstm(n, h, gate=True, peep=False, big=1.0):       # the matrices of one direction, in the order of the file
    m = lambda *shape: K(f(*shape, lo=-big, hi=big)); w = [m(h, n) for _ in range(4)]; r = [m(h, h) for _ in range(4)]; p = [m(h) for _ in range(3)] if peep else [None] * 3; b = [m(h) for _ in range(4)]
    if not gate: w[0] = r[0] = b[0] = p[0] = None
    return w + r + p + b
def sequence(**kw): return options("UnidirectionalSequenceLSTMOptions", **{**dict(fusedActivationFunction=A.TANH, cellClip=10.0, projClip=0.0, timeMajor=False), **kw})
for name, kw, o, big in (("", {}, {}, 1), (" time first", {}, dict(timeMajor=True), 1), (" without input gate", dict(gate=False), {}, 1), (" peepholes", dict(peep=True), {}, 1), (" peepholes without input gate", dict(peep=True, gate=False), {}, 1), (" the cell reaches its limit", {}, dict(cellClip=.4), 2), (" no limit", {}, dict(cellClip=0.0), 1), (" relu", {}, dict(fusedActivationFunction=A.RELU), .5)):
    one("UNIDIRECTIONAL_SEQUENCE_LSTM" + name, O.UNIDIRECTIONAL_SEQUENCE_LSTM, [f(5, 2, 3) if o.get("timeMajor") else f(2, 5, 3)] + lstm(3, 4, big=big, **kw) + [None, None, Var(2, 4), Var(2, 4)] + [None] * 4, sequence(**o), again=2)
one("LSTM", O.LSTM, [f(2, 3)] + lstm(3, 4) + [None, None, Var(2, 4), Var(2, 4)] + [None] * 4, options("LSTMOptions", fusedActivationFunction=A.TANH, cellClip=10.0, projClip=0.0), again=2)
for name, merge, time in ((" merged", True, False), ("", False, False), (" time first", True, True)):
    n = 1 if merge and not time else 2              # with the batch first and both results in one, TensorFlow Lite steps through the state by the width of the result: past its end for a second text
    one("BIDIRECTIONAL_SEQUENCE_LSTM" + name, O.BIDIRECTIONAL_SEQUENCE_LSTM, [f(5, n, 3) if time else f(n, 5, 3)] + lstm(3, 4) + [None, None] + lstm(3, 4) + [None, None] + [Var(n, 4) for _ in range(4)] + [None] * 9, options("BidirectionalSequenceLSTMOptions", fusedActivationFunction=A.TANH, cellClip=10.0, projClip=0.0, mergeOutputs=merge, timeMajor=time), (F,) if merge else (F, F), again=1)
    one("BIDIRECTIONAL_SEQUENCE_RNN" + name, O.BIDIRECTIONAL_SEQUENCE_RNN, [f(5, 2, 3) if time else f(2, 5, 3)] + [K(f(4, 3, lo=-1, hi=1)), K(f(4, 4, lo=-1, hi=1)), K(f(4)), Var(2, 4), K(f(4, 3, lo=-1, hi=1)), K(f(4, 4, lo=-1, hi=1)), K(f(4)), Var(2, 4), None, None, None], options("BidirectionalSequenceRNNOptions", fusedActivationFunction=A.TANH, mergeOutputs=merge, timeMajor=time), (F,) if merge else (F, F), again=1)
for name, act, time in (("", A.TANH, False), (" relu time first", A.RELU, True)): one("UNIDIRECTIONAL_SEQUENCE_RNN" + name, O.UNIDIRECTIONAL_SEQUENCE_RNN, [f(5, 2, 3) if time else f(2, 5, 3), K(f(4, 3, lo=-.5, hi=.5)), K(f(4, 4, lo=-.5, hi=.5)), K(f(4)), Var(2, 4)], options("SequenceRNNOptions", fusedActivationFunction=act, timeMajor=time), again=2)
one("RNN", O.RNN, [f(2, 3), K(f(4, 3)), K(f(4, 4)), K(f(4)), Var(2, 4)], options("RNNOptions", fusedActivationFunction=A.TANH), again=2)

# -- what a model keeps from one run to the next
for name, rank, act, bias in (("", 1, A.NONE, True), (" rank 2 relu", 2, A.RELU, True), (" without bias", 2, A.NONE, False)):
    one("SVDF" + name, O.SVDF, [f(2, 5), K(f(6, 5, lo=-1, hi=1)), K(f(6, 4, lo=-1, hi=1)), K(f(6 // rank)) if bias else None, Var(2, 24)], options("SVDFOptions", rank=rank, fusedActivationFunction=act), again=6)
def handle(name="v"): return (O.VAR_HANDLE, [], ("resource",), options("VarHandleOptions", container="", sharedName=name), 1)
add, no = options("AddOptions"), options("ReadVariableOptions"); assign = options("AssignVariableOptions"); once = lambda k: (O.CALL_ONCE, [], (), options("CallOnceOptions", initSubgraphIndex=k), 1)
def first(name, v): return Part([], [handle(name), (O.ASSIGN_VARIABLE, [(0,), K(v)], (), assign, 1)], [], [[]])
case("a counter", [once(1), handle(), (O.READ_VARIABLE, [(0,)], (F,), no, 1), (O.ADD, [(1,), f(2, 3)], (F,), add, 1), (O.ASSIGN_VARIABLE, [(0,), (2,)], (), assign, 1)], [1, 2], parts=[first("v", f(2, 3))], again=3)
case("written before it is read", [once(1), handle(), (O.ASSIGN_VARIABLE, [(0,), f(2, 3)], (), assign, 1), (O.READ_VARIABLE, [(0,)], (F,), no, 1), (O.MUL, [(1,), K(np.float32(2))], (F,), options("MulOptions"), 1)], [2], parts=[first("v", f(2, 3))], again=1)
case("never written", [once(1), handle(), (O.READ_VARIABLE, [(0,)], (F,), no, 1), (O.ADD, [(1,), f(3)], (F,), add, 1)], [2], parts=[first("v", f(3))], again=2)
p = first("a", f(4)); p2 = first("b", f(4)); p.ops += [(o[0], [(k[0] + 1,) if isinstance(k, tuple) else k for k in o[1]], *o[2:]) for o in p2.ops]; p.shapes = [[], []]
case("two change places", [once(1), handle("a"), handle("b"), (O.READ_VARIABLE, [(0,)], (F,), no, 1), (O.READ_VARIABLE, [(1,)], (F,), no, 1), (O.ASSIGN_VARIABLE, [(0,), (3,)], (), assign, 1), (O.ASSIGN_VARIABLE, [(1,), (2,)], (), assign, 1), (O.SUB, [(2,), f(4)], (F,), options("SubOptions"), 1)], [4], parts=[p], again=3)
window = [once(1), handle(), (O.READ_VARIABLE, [(0,)], (F,), no, 1), (O.CONCATENATION, [(1,), f(1, 2, 3)], (F,), options("ConcatenationOptions", axis=1), 1), (O.SLICE, [(2,), K(np.int32([0, 2, 0])), K(np.int32([-1, -1, -1]))], (F,), options("SliceOptions"), 1), (O.ASSIGN_VARIABLE, [(0,), (3,)], (), assign, 1), (O.MEAN, [(2,), K(np.int32([1]))], (F,), options("ReducerOptions", keepDims=False), 1)]
case("a window that moves on", window, [4], parts=[first("v", np.zeros((1, 4, 3), np.float32))], again=4)

# -- parts of the file as branches, loops and operators
s23 = [((2, 3), F)]; w = f(3, 3)
yes = Part(s23, [(O.FULLY_CONNECTED, [P(0), K(w), K(f(3))], (F,), options("FullyConnectedOptions"), 1), (O.TANH, [(0,)], (F,), None, 1)], [1], [[2, 3], [2, 3]]); neg = Part(s23, [(O.NEG, [P(0)], (F,), options("NegOptions"), 1)], [0], [[2, 3]]); same = Part(s23, [(O.ADD, [P(0), K(np.float32(0))], (F,), add, 1)], [0], [[2, 3]])
branch = lambda a=1, b=2: options("IfOptions", thenSubgraphIndex=a, elseSubgraphIndex=b)
for c in (True, False): case(f"IF {c}", [(O.IF, [np.array([c]), f(2, 3)], (F,), branch(), 1)], parts=[yes, neg])
case("IF on what the run computes", [(O.SUM, [f(2, 3), K(np.int32([0, 1]))], (F,), options("ReducerOptions", keepDims=False), 1), (O.GREATER, [(0,), K(np.float32(0))], (B,), options("GreaterOptions"), 1), (O.IF, [(1,), f(2, 3)], (F,), branch(), 1), (O.ABS, [(2,)], (F,), options("AbsOptions"), 1)], [2, 3], parts=[yes, neg], again=4)
inner = Part([((), "bool"), ((2, 3), F)], [(O.IF, [P(0), P(1)], (F,), branch(3, 4), 1), (O.MUL, [(0,), K(np.float32(2))], (F,), options("MulOptions"), 1)], [1], [[2, 3], [2, 3]]); plain = Part([((), "bool"), ((2, 3), F)], [(O.NEG, [P(1)], (F,), options("NegOptions"), 1)], [0], [[2, 3]])
for a, b in ((True, True), (True, False), (False, True)): case(f"IF in an IF {a} {b}", [(O.IF, [np.array(a), np.array(b), f(2, 3)], (F,), branch(), 1)], parts=[inner, plain, yes, neg])
st = [((), I), ((2, 3), F)]; loop = options("WhileOptions", condSubgraphIndex=1, bodySubgraphIndex=2)
less = Part(st, [(O.LESS, [P(0), K(np.int32(5))], (B,), options("LessOptions"), 1)], [0], [[]]); step = Part(st, [(O.ADD, [P(0), K(np.int32(1))], (I,), add, 1), (O.FULLY_CONNECTED, [P(1), K(w), K(f(3))], (F,), options("FullyConnectedOptions"), 1), (O.TANH, [(1,)], (F,), None, 1)], [0, 2], [[], [2, 3], [2, 3]])
for n in (0, 3, 7): case(f"WHILE from {n}", [(O.WHILE, [np.array(n, np.int32), f(2, 3)], (I, F), loop, 1)], parts=[less, step])
swap = Part([((), I), ((4,), F), ((4,), F)], [(O.ADD, [P(0), K(np.int32(1))], (I,), add, 1), (O.ADD, [P(1), P(2)], (F,), add, 1), (O.ADD, [P(1), K(np.float32(0))], (F,), add, 1)], [0, 1, 2], [[], [4], [4]]); less3 = Part([((), I), ((4,), F), ((4,), F)], less.ops, [0], [[]])
case("WHILE where values change places", [(O.WHILE, [np.array(0, np.int32), f(4), f(4)], (I, F, F), loop, 1), (O.SUB, [(1,), (2,)], (F,), options("SubOptions"), 1)], [0, 2, 3], parts=[less3, swap])
o = fb.StableHLOCompositeOptionsT(); o.name = "somebody.operator"; o.decompositionSubgraphIndex = 1; o.compositeAttributes = np.frombuffer(bytes(flexbuffers.Dumps({})), np.uint8); case("STABLEHLO_COMPOSITE", [(O.STABLEHLO_COMPOSITE, [f(2, 3)], (F,), ("second", fb.BuiltinOptions2.StableHLOCompositeOptions, o), 1)], parts=[yes])

# -- the end of a detector: 40 boxes around their anchors, 5 kinds of things with or without the background
anchors = np.concatenate([rng.random((40, 2)), rng.random((40, 2)) * .3 + .1], 1).astype(np.float32); four = (F,) * 4
for name, kinds, kw in (("", 6, {}), (" two classes a box", 6, dict(max_classes_per_detection=2)), (" one box after the other", 6, dict(use_regular_nms=True, detections_per_class=4)), (" without background", 5, dict(max_detections=30)), (" hardly any", 6, dict(nms_score_threshold=.97))):
    o = {**dict(max_detections=8, max_classes_per_detection=1, use_regular_nms=False, nms_score_threshold=.3, nms_iou_threshold=.4, num_classes=5, y_scale=10., x_scale=10., h_scale=5., w_scale=5.), **kw}
    one("TFLite_Detection_PostProcess" + name, O.CUSTOM, [f(1, 40, 4), rng.random((1, 40, kinds)).astype(np.float32), K(anchors)], ("custom", "TFLite_Detection_PostProcess", bytes(flexbuffers.Dumps(o))), four)

# -- weights of which the file has only those that are not zero
def holes(v, keep=.3): return np.where(rng.random(v.shape) < keep, v, 0).astype(v.dtype)
def blocks_of(v, d, n): shape = list(v.shape); shape[d] //= n; return (v * np.repeat(rng.random(shape) < .4, n, d)).astype(v.dtype)
dense, plus = options("DensifyOptions"), options("AddOptions")
for name, t in (("rows", Thin(holes(f(4, 6)), [0, 1], "ds")), ("columns first, 16-bit lists", Thin(holes(f(5, 7)), [1, 0], "ds", numbers=2)), ("both sparse, 8-bit lists", Thin(holes(f(6, 5), .1), [0, 1], "ss", numbers=3)), ("blocks of 4", Thin(blocks_of(f(4, 12), 1, 4), [0, 1, 2], "dsd", [(1, 4)])),
                ("blocks of 2 by 3", Thin(blocks_of(blocks_of(f(4, 9), 0, 2), 1, 3), [0, 1, 2, 3], "dsdd", [(0, 2), (1, 3)])), ("three dimensions, turned", Thin(holes(f(3, 4, 5)), [2, 0, 1], "dss")), ("nothing but zeros", Thin(np.zeros((3, 4), np.float32), [0, 1], "ds"))):
    if t.stored.size: case("DENSIFY " + name, [(O.DENSIFY, [t], (F,), dense, 1), (O.ADD, [(0,), f(*t.v.shape)], (F,), plus, 1)], [1])
case("DENSIFY float16", [(O.DENSIFY, [Thin(holes(f(4, 6)).astype(np.float16), [0, 1], "ds")], ("float16",), dense, 1), (O.DEQUANTIZE, [(0,)], (F,), options("DequantizeOptions"), 1), (O.ADD, [(1,), f(4, 6)], (F,), plus, 1)], [2])
case("DENSIFY int8", [(O.DENSIFY, [Thin(holes(i(4, 6, lo=-90, hi=90, t=np.int8)), [0, 1], "ds", grid=([.05], [0], 0))], (("int8", .05, 0),), dense, 1), (O.DEQUANTIZE, [(0,)], (F,), options("DequantizeOptions"), 1), (O.ADD, [(1,), f(4, 6)], (F,), plus, 1)], [2])
one("FULLY_CONNECTED sparse weights", O.FULLY_CONNECTED, [f(3, 8), Thin(holes(f(5, 8)), [0, 1], "ds"), K(f(5))], options("FullyConnectedOptions")); one("FULLY_CONNECTED sparse weights in blocks", O.FULLY_CONNECTED, [f(3, 12), Thin(blocks_of(f(5, 12), 1, 4), [0, 1, 2], "dsd", [(1, 4)]), K(f(5))], options("FullyConnectedOptions"))

# -- sound and complex numbers
def sound(name, window, step, square, channels=1, n=900): return ("custom", name, bytes(flexbuffers.Dumps(dict(window_size=window, stride=step, magnitude_squared=square))))
t = np.arange(900) / 8000; tones = (np.sin(2 * np.pi * 440 * t) + .5 * np.sin(2 * np.pi * 1700 * t) + .1 * rng.random(900)).astype(np.float32)
for name, window, step, square, x in (("energy", 200, 80, True, tones[:, None]), ("two channels, size", 160, 100, False, np.stack([tones, tones[::-1]], 1)), ("a window of a power of two", 256, 128, True, tones[:, None]), ("one frame", 900, 10, False, tones[:, None])): one("AudioSpectrogram " + name, O.CUSTOM, [x], sound("AudioSpectrogram", window, step, square))
mel = lambda **o: ("custom", "Mfcc", bytes(flexbuffers.Dumps(o))); speech = dict(upper_frequency_limit=3800., lower_frequency_limit=60., filterbank_channel_count=20, dct_coefficient_count=12)
one("Mfcc", O.CUSTOM, [f(2, 5, 257, lo=0, hi=40), K(np.int32(16000))], mel(upper_frequency_limit=4000., lower_frequency_limit=20., filterbank_channel_count=40, dct_coefficient_count=13)); one("Mfcc all bands, narrow", O.CUSTOM, [f(1, 3, 65, lo=0, hi=9), K(np.int32(8000))], mel(upper_frequency_limit=3500., lower_frequency_limit=300., filterbank_channel_count=8, dct_coefficient_count=8))
case("from sound to Mfcc", [(O.CUSTOM, [tones[:, None]], (F,), sound("AudioSpectrogram", 240, 80, True), 1), (O.CUSTOM, [(0,), K(np.int32(8000))], (F,), mel(**speech), 1)], [1])
TYPES[np.dtype("complex64")] = T.COMPLEX64; C = "complex64"
for name, x, size in (("as large", f(2, 8, 16), (8, 16)), ("filled up", f(3, 5, 11), (8, 16)), ("cut off", f(9, 20), (4, 16)), ("one row", f(2, 1, 16), (1, 16))):
    case("RFFT2D " + name, [(O.RFFT2D, [x, K(np.int32(size))], (C,), options("Rfft2dOptions"), 1), (O.REAL, [(0,)], (F,), None, 1), (O.IMAG, [(0,)], (F,), None, 1), (O.COMPLEX_ABS, [(0,)], (F,), None, 1)], [1, 2, 3])

# -- lookups
keys = np.int32([-7, 0, 3, 8, 21, 40]); one("HASHTABLE_LOOKUP", O.HASHTABLE_LOOKUP, [np.int32([3, 40, 5, -7, 3, 41, -8]), K(keys), K(f(6, 2, 3))], out=(F, "uint8")); one("HASHTABLE_LOOKUP whole numbers", O.HASHTABLE_LOOKUP, [np.int32([0, 1, 21]), K(keys), K(i(6, 2))], out=(I, "uint8"))
for k, name in enumerate(("sum", "mean", "sqrtn")):
    e = lambda: options("EmbeddingLookupSparseOptions", combiner=k)
    one(f"EMBEDDING_LOOKUP_SPARSE {name}", O.EMBEDDING_LOOKUP_SPARSE, [np.int32([2, 0, 4, 4, 1]), np.int32([[0, 0], [0, 2], [1, 0], [3, 1], [3, 3]]), K(np.int32([5, 4])), f(5, lo=.2, hi=2), f(6, 3)], e()); one(f"EMBEDDING_LOOKUP_SPARSE {name}, more dimensions", O.EMBEDDING_LOOKUP_SPARSE, [np.int32([2, 0, 4, 1]), np.int32([[0, 1, 0], [0, 1, 2], [1, 0, 1], [1, 2, 0]]), K(np.int32([2, 3, 4])), f(4, lo=.2, hi=2), f(5, 2, 3)], e())

# -- further forms of operators from above
def deep(pad, s=(1, 1, 1), d=(1, 1, 1), act=A.NONE): return options("Conv3DOptions", padding=pad, strideD=s[0], strideH=s[1], strideW=s[2], dilationDFactor=d[0], dilationHFactor=d[1], dilationWFactor=d[2], fusedActivationFunction=act)
P1, P0 = fb.Padding.SAME, fb.Padding.VALID
for name, size, w, x, bias, o in (("same", (1, 6, 8, 6, 3), (3, 3, 2), (3, 4, 2), True, deep(P1, (2, 2, 3))), ("valid", (1, 5, 7, 6, 3), (2, 3, 2), (2, 3, 5), True, deep(P0, (3, 2, 1), act=A.RELU)), ("dilated, without bias", (2, 4, 5, 6, 3), (2, 2, 3), (4, 5, 6), False, deep(P1, d=(1, 2, 2))), ("steps longer than the window", (1, 4, 9, 6, 3), (2, 2, 1), (2, 3, 2), True, deep(P1, (2, 3, 3)))):
    one("CONV_3D_TRANSPOSE " + name, O.CONV_3D_TRANSPOSE, [K(np.int32(size)), K(f(*w, 3, 2)), f(size[0], *x, 2)] + ([K(f(3))] if bias else []), o)
many = rng.random((30, 2)).astype(np.float32) * 6; many = np.concatenate([many, many + rng.random((30, 2)).astype(np.float32) * 3 + .5], 1).astype(np.float32); points = rng.random(30).astype(np.float32)
for name, most, iou, low, sigma in (("soft", 12, .5, .1, .5), ("soft, everything overlaps a little", 30, 1., .02, .3), ("soft with a low limit", 9, .1, .2, .9)): one("NON_MAX_SUPPRESSION_V5 " + name, O.NON_MAX_SUPPRESSION_V5, [many, points, K(np.int32(most)), K(np.float32(iou)), K(np.float32(low)), K(np.float32(sigma))], options("NonMaxSuppressionV5Options"), (I, F, I))
half = np.float32([[0, 0, 2, 1], [0, 0, 1, 1], [0, 0, 2, 1], [5, 5, 6, 6]]); one("NON_MAX_SUPPRESSION_V4 an overlap of just the limit", O.NON_MAX_SUPPRESSION_V4, [half, np.float32([.9, .8, .7, .6]), K(np.int32(4)), K(np.float32(.5)), K(np.float32(0))], options("NonMaxSuppressionV4Options"), (I, I))
one("NON_MAX_SUPPRESSION_V4 a limit of 0", O.NON_MAX_SUPPRESSION_V4, [half, np.float32([.9, .8, .7, .6]), K(np.int32(4)), K(np.float32(0)), K(np.float32(0))], options("NonMaxSuppressionV4Options"), (I, I))

# -- what TensorFlow Lite took over from StableHLO
def second(name, **kw):
    o = getattr(fb, name + "T")()
    for k, v in kw.items(): assert hasattr(o, k), f"{name} has no {k}: {list(vars(o))}"; setattr(o, k, v)
    return ("second", getattr(fb.BuiltinOptions2, name), o)
for n in ("ADD", "MULTIPLY", "MAXIMUM", "MINIMUM"): one("STABLEHLO_" + n, getattr(O, "STABLEHLO_" + n), [f(2, 3, 4), f(2, 3, 4)]); one(f"STABLEHLO_{n} whole numbers", getattr(O, "STABLEHLO_" + n), [i(3, 4), i(3, 4)], out=(I,))
for t in (np.int8, np.int16, np.int32): one(f"STABLEHLO_SHIFT_LEFT {t.__name__}", O.STABLEHLO_SHIFT_LEFT, [i(4, 6, lo=-100, hi=100, t=t), i(4, 6, lo=0, hi=12, t=t)], out=(t.__name__,))
for name, low, high, between in (("around", (1, 0, 2), (0, 3, 1), (0, 0, 0)), ("between", (0, 0, 0), (0, 0, 0), (1, 0, 2)), ("all of it", (1, 2, 0), (2, 0, 1), (0, 2, 1)), ("cut", (-1, 1, 0), (0, -2, -1), (0, 0, 0)), ("cut between", (-1, 0, 2), (1, -3, -1), (1, 2, 0))): one("STABLEHLO_PAD " + name, O.STABLEHLO_PAD, [f(3, 4, 5), K(np.float32(.5))], second("StablehloPadOptions", edgePaddingLow=list(low), edgePaddingHigh=list(high), interiorPadding=list(between)))
three = Part(s23, [(O.ABS, [P(0)], (F,), options("AbsOptions"), 1)], [0], [[2, 3]])
for n in (-1, 0, 1, 2, 9): one(f"STABLEHLO_CASE {n}", O.STABLEHLO_CASE, [np.array(n, np.int32), f(2, 3)], second("StablehloCaseOptions", branchSubgraphIndices=[1, 2, 3]), parts=[yes, neg, three])
def picks(offset, collapsed, mapped, vector, sizes): return second("StablehloGatherOptions", offsetDims=offset, collapsedSliceDims=collapsed, startIndexMap=mapped, indexVectorDim=vector, sliceSizes=sizes, indicesAreSorted=False)
def gathered(x, at, o):
    o = o[2]; places = [n for d, n in enumerate(at.shape) if d != o.indexVectorDim]; window = [n for d, n in enumerate(o.sliceSizes) if d not in o.collapsedSliceDims]; rank = len(places) + len(window)
    return [window.pop(0) if d in o.offsetDims else places.pop(0) for d in range(rank)]
for name, x, at, o in (("rows", f(6, 4), np.int32([[5], [0], [2]]), picks([1], [0], [0], 1, [1, 4])), ("windows", f(3, 4, 5), np.int32([[[0, 0], [1, 3]], [[2, 1], [0, 2]]]), picks([2, 3], [0], [0, 2], 2, [1, 2, 2])), ("over the edge", f(5, 6), np.int32([[9, -3], [3, 4], [-1, 5]]), picks([1, 2], [], [0, 1], 1, [2, 3])),
                       ("offsets first, places in the first dimension", f(4, 5, 3), np.int32([[0, 3, 1], [4, 0, 2]]), picks([0, 1], [1], [0, 1], 0, [2, 1, 3])), ("places without a dimension of their own", f(7, 2), np.int32([6, 1, 3, 3]), picks([1], [0], [0], 1, [1, 2])), ("turned map", f(4, 5), np.int32([[1, 3], [4, 0]]), picks([], [0, 1], [1, 0], 1, [1, 1]))):
    one("STABLEHLO_GATHER " + name, O.STABLEHLO_GATHER, [x, at], o, sizes=[gathered(x, at, o)])
pair = [((), F), ((), F)]; joins = dict(replace=Part(pair, [], [P(1)], []), **{n: Part(pair, [(getattr(O, "STABLEHLO_" + c), [P(0), P(1)], (F,), None, 1)], [0], [[]]) for n, c in (("add", "ADD"), ("multiply", "MULTIPLY"), ("maximum", "MAXIMUM"), ("minimum", "MINIMUM"))})
def puts(window, inserted, mapped, vector): return second("StablehloScatterOptions", updateWindowDims=window, insertedWindowDims=inserted, scatterDimsToOperandDims=mapped, indexVectorDim=vector, indicesAreSorted=False, uniqueIndices=False, updateComputationSubgraphIndex=1)
for name, how, x, at, u, o in (("rows", "replace", f(6, 4), np.int32([[5], [0], [2]]), f(3, 4), puts([1], [0], [0], 1)), ("rows twice", "add", f(6, 4), np.int32([[1], [4], [1]]), f(3, 4), puts([1], [0], [0], 1)), ("windows", "multiply", f(3, 4, 5), np.int32([[0, 0], [1, 3], [2, 1]]), f(3, 2, 2), puts([1, 2], [0], [0, 2], 1)),
                               ("partly outside", "maximum", f(5, 6), np.int32([[4, 4], [-1, 0], [2, 5]]), f(3, 2, 3), puts([1, 2], [], [0, 1], 1)), ("places in the first dimension", "minimum", f(4, 5, 3), np.int32([[0, 3, 1], [4, 0, 2]]), f(3, 3, 1), puts([1, 2], [1], [0, 1], 0))):          # windows of single values end the process
    one(f"STABLEHLO_SCATTER {name}, {how}", O.STABLEHLO_SCATTER, [x, at, u], o, parts=[joins[how]])
def windowed(size, steps, base, apart, pads): return second("StablehloReduceWindowOptions", windowDimensions=size, windowStrides=steps, baseDilations=base, windowDilations=apart, padding=pads, bodySubgraphIndex=1)
for name, how, x, first_value, o in (("sums", "add", f(1, 6, 7, 2), 0., windowed([1, 2, 3, 1], [1, 2, 2, 1], [1] * 4, [1] * 4, [0] * 8)), ("the most, with a border", "maximum", f(1, 5, 6, 2), -99., windowed([1, 3, 3, 1], [1, 2, 2, 1], [1] * 4, [1] * 4, [0, 0, 1, 1, 0, 1, 0, 0])), ("the least, apart", "minimum", f(6, 7), 1., windowed([2, 3], [1, 1], [1, 1], [3, 2], [0, 0, 1, 0])),
                                     ("products between zeros", "multiply", f(4, 5), 1.5, windowed([2, 2], [1, 2], [2, 3], [1, 1], [1, 0, 0, 2])), ("a border cut away", "add", f(6, 7), .25, windowed([2, 2], [2, 1], [1, 1], [1, 1], [-1, 0, 0, -2])), ("running sums", "add", f(3, 6), 0., windowed([1, 6], [1, 1], [1, 1], [1, 1], [0, 0, 5, 0]))):
    one(f"STABLEHLO_REDUCE_WINDOW {name}", O.STABLEHLO_REDUCE_WINDOW, [x, K(np.float32(first_value))], o, parts=[joins[how]])
for k, name in ((1, "add"), (2, "multiply"), (3, "minimum"), (4, "maximum")): one("REDUCE_WINDOW " + name, O.REDUCE_WINDOW, [f(5, 7), K(np.float32(1)), K(np.int64([2, 3])), K(np.int64([1, 2])), K(np.int64([2, 1]))], second("ReduceWindowOptions", reduceFunction=k))
for k, name in ((5, "all"), (6, "any")): one("REDUCE_WINDOW " + name, O.REDUCE_WINDOW, [rng.random((5, 7)) < (.8 if k == 5 else .2), K(np.array(k == 5)), K(np.int64([2, 2])), K(np.int64([1, 2])), K(np.int64([1, 1]))], second("ReduceWindowOptions", reduceFunction=k), (B,))

# -- what MediaPipe adds. It takes one picture and gives one list, so the file cuts its inputs out of the picture and puts its results one behind the other.
waiting = []
def added(name, operator, inputs, opt, shapes, version=1, within=0, answer=None):
    given = [x for x in inputs if not isinstance(x, K)]; x = np.concatenate([g.ravel() for g in given]).astype(np.float32).reshape(1, 1, -1, 1); ops = [(O.RESHAPE, [x, K(np.int32([x.size]))], (F,), options("ReshapeOptions", newShape=[x.size]), 1)]; sizes = [[x.size]]; ins = []; at = 0
    def add_op(op, *shape): ops.append(op); sizes.extend(list(s) for s in shape); return len(sizes) - 1
    for g in inputs:
        if isinstance(g, K): ins.append(g); continue
        piece = add_op((O.SLICE, [(0,), K(np.int32([at])), K(np.int32([g.size]))], (F,), options("SliceOptions"), 1), [g.size]); at += g.size
        ins.append((add_op((O.RESHAPE, [(piece,), K(np.int32(g.shape))], (F,), options("ReshapeOptions", newShape=list(g.shape)), 1), g.shape),))
    last = add_op((O.CUSTOM, ins, (F,) * len(shapes), ("custom", operator, opt), version), *shapes); flats = []
    for k, s in enumerate(shapes): n = int(np.prod(s)); flats.append((add_op((O.RESHAPE, [(last - len(shapes) + 1 + k,), K(np.int32([n]))], (F,), options("ReshapeOptions", newShape=[n]), 1), [n]),))
    out = add_op((O.CONCATENATION, flats, (F,), options("ConcatenationOptions", axis=0), 1), [sum(int(np.prod(s)) for s in shapes)]) if len(flats) > 1 else flats[0][0]
    data, feeds = build(ops, [out], sizes); waiting.append((operator + " " + name, ops, data, feeds, within, answer))
def several():                                  # points and sizes as lists of one type, which is how TensorFlow's converter writes them
    def write(**kw):
        b = flexbuffers.Builder()
        with b.Map():
            for k, v in kw.items():
                b.Key(k)
                if isinstance(v, (list, tuple)): b.TypedVectorFromElements(list(v))
                else: b.Add(v)
        return bytes(b.Finish())
    return write
flex = several(); SAME, VALID = 1, 2
for name, pad, (h, w), (sy, sx) in (("same", SAME, (3, 3), (2, 2)), ("valid", VALID, (3, 2), (2, 1)), ("same, steps longer than the window", SAME, (2, 2), (3, 3)), ("same, steps of 1", SAME, (4, 3), (1, 1))):
    size = lambda n, k, s: s * (n - 1) + k - (max(0, k - (n - 1) % s - 1) if pad == SAME else 0)
    added(name, "Convolution2DTransposeBias", [f(1, 4, 5, 3), K(f(2, h, w, 3)), K(f(2))], struct.pack("<5i", pad, sx, sy, 0, 0), [[1, size(4, h, sy), size(5, w, sx), 2]])
def pooled(n, k, s, pad): return (n + s - 1) // s if pad == SAME else (n - k + s) // s
for name, pad, (h, w), (sy, sx), act, n in (("same", SAME, (2, 2), (2, 2), 0, 1), ("valid", VALID, (2, 3), (2, 3), 0, 1), ("windows that overlap", SAME, (3, 2), (1, 2), 0, 1), ("relu", SAME, (2, 2), (2, 2), 1, 1), ("relu6, two pictures", SAME, (3, 3), (2, 2), 3, 2)):
    x = f(n, 7, 6, 3, lo=-3, hi=8 if act == 3 else 1); s = [n, pooled(7, h, sy, pad), pooled(6, w, sx, pad), 3]; o = struct.pack("<6i", pad, sx, sy, w, h, act)
    added(name, "MaxPoolingWithArgmax2D", [x], o, [s, s])
    added(name, "MaxUnpooling2D", [f(n, 3, 4, 2), (rng.integers(0, h * w, (n, 3, 4, 2)) + .1).astype(np.float32)], o, [[n, 3 * h, 4 * w, 2]])
def turned(angle, size, dx, dy): c, s = np.cos(angle) * size, np.sin(angle) * size; return np.float32([[c, -s, 0, dx], [s, c, 0, dy], [0, 0, 1, 0], [0, 0, 0, 1]]).reshape(1, 4, 4)
for name, m in (("turned", turned(.4, .8, 2.3, 1.1)), ("partly outside", turned(-.7, 1.6, -1.2, 3.4)), ("as it is", turned(0, 1, 0, 0))):
    added(name, "TransformTensorBilinear", [f(1, 7, 9, 4), m], flex(output_height=5, output_width=6), [[1, 5, 6, 4]], version=2, within=1e-5)
for d in (2, 3): added(f"{d} coordinates", "TransformLandmarks", [f(1, 6, d, lo=0, hi=9), turned(.4, .8, 2.3, 1.1)], b"", [[1, 6, d]], version=2)
face = f(1, 9, 3, lo=0, hi=60)
for name, o in (("eye", dict(subset_idxs=[1, 2, 3, 4, 5, 6], left_rotation_idx=1, right_rotation_idx=7, target_rotation_radians=0., output_height=16, output_width=16, scale_x=1.5, scale_y=1.5)),
                ("odd number of points", dict(subset_idxs=[0, 8, 3], left_rotation_idx=8, right_rotation_idx=2, target_rotation_radians=1.2, output_height=12, output_width=20, scale_x=1.25, scale_y=2.))):
    added(name, "Landmarks2TransformMatrix", [face], flex(**o), [[1, 4, 4]], version=2, within=1e-5)
added("places inside and outside", "Resampler", [f(1, 5, 6, 3), f(1, 5, 6, 2, lo=-1.5, hi=6.5)], b"", [[1, 5, 6, 3]], within=2e-6)
# the first versions of three of them are in files, but MediaPipe registers them for its graphics backends only: their formulas, as in its sources
def cut(x, m, h, w):
    out = np.zeros((1, h, w, x.shape[3])); m = m.astype(np.float64).ravel(); at = lambda y, c: x[0, y, c] if 0 <= y < x.shape[1] and 0 <= c < x.shape[2] else 0
    for oy in range(h):
        for ox in range(w):
            tx, ty = m[0] * ox + m[1] * oy + m[3], m[4] * ox + m[5] * oy + m[7]
            if 0 <= tx <= x.shape[2] - 1 and 0 <= ty <= x.shape[1] - 1:
                c, y = int(tx), int(ty); r, l = tx - c, ty - y; out[0, oy, ox] = (1 - l) * ((1 - r) * at(y, c) + r * at(y, c + 1)) + l * ((1 - r) * at(y + 1, c) + r * at(y + 1, c + 1))
    return out
x, m = f(1, 7, 9, 4), turned(.4, .8, 2.3, 1.1); added("first version", "TransformTensorBilinear", [x, m], flex(mode="bilinear", output_size=[5, 6]), [[1, 5, 6, 4]], within=1e-5, answer=cut(x, m, 5, 6))
x = f(1, 1, 1, 18, lo=0, hi=9); y = x.reshape(6, 3).astype(np.float64).copy(); y[:, :2] = x.reshape(6, 3)[:, :2] @ m[0, :2, :2].T + m[0, :2, 3] * .5
added("first version", "TransformLandmarks", [x, m], flex(dimensions=3, scale=.5), [[1, 1, 1, 18]], answer=y)
def box(p, o):
    p = p.reshape(-1, 3)[:, :2].astype(np.float64); d = p[o["right_rotation_idx"]] - p[o["left_rotation_idx"]]; a = -np.arctan(d[1] / d[0]); turn = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    q = p[o["subset"]] @ turn(a).T; size = (q.max(0) - q.min(0)) * o["bbox_size_multiplier"] / o["landmarks_range"]; mid = turn(-a) @ ((q.max(0) + q.min(0)) / 2) / o["landmarks_range"] * 2 - 1
    three = lambda a, b: np.block([[a, np.reshape(b, (2, 1))], [np.zeros((1, 2)), np.ones((1, 1))]]); (ih, iw), (oh, ow) = o["input_hw"], o["output_hw"]; half = np.array([(iw - 1) / 2, (ih - 1) / 2])
    t = three(np.diag(half), half) @ three(turn(-a), mid) @ three(np.diag(size), [0, 0]) @ three(np.diag([2 / (ow - 1), 2 / (oh - 1)]), [-1, -1]); r = np.eye(4); r[:2, :2], r[:2, 3] = t[:2, :2], t[:2, 2]; return r
o = dict(dimensions=3, landmarks_range=64, bbox_size_multiplier=1.5, left_rotation_idx=1, right_rotation_idx=7, subset=[1, 2, 3, 4, 5, 6], input_hw=[32, 48], output_hw=[16, 20])
added("first version", "Landmarks2TransformMatrix", [face.reshape(1, 1, 1, 27)], flex(**o), [[1, 4, 4]], within=1e-5, answer=box(face, o))
# -- operators that only move values, where the output has another scale than an input
case("CONCATENATION uint8 three scales", [(O.CONCATENATION, [Q(f(2, 3, 4), .0237, 120, "uint8"), Q(f(2, 3, 2), .0413, 130, "uint8"), Q(f(2, 3, 1), .0191, 100, "uint8")], (("uint8", .0413, 128),), options("ConcatenationOptions", axis=2), 2), (O.DEQUANTIZE, [(0,)], (F,), options("DequantizeOptions"), 1)], [1])          # the operator behind it shows whether it was rounded

with tempfile.TemporaryDirectory() as folder:
    for k, (name, ops, data, feeds, within, answer) in enumerate(waiting):
        if answer is None: open(f"{folder}/{k:03}.tflite", "wb").write(data); np.save(f"{folder}/{k:03}.npy", feeds[0])
    if os.environ.get("MEDIAPIPE_PYTHON"): subprocess.run([os.environ["MEDIAPIPE_PYTHON"], os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_in_mediapipe.py"), folder])
    for k, (name, ops, data, feeds, within, answer) in enumerate(waiting):
        if answer is None and not os.path.exists(f"{folder}/{k:03}.out.npy"): print("LEFT OUT", name, "MediaPipe gave nothing"); continue
        y = np.asarray(np.load(f"{folder}/{k:03}.out.npy") if answer is None else answer, np.float32).ravel()
        cases.append(dict(name=name, ops=[CODES[o[0]] for o in ops], model=base64.b64encode(data).decode(), inputs=[flat(x) for x in feeds], outputs=[flat(y)], **(dict(within=within) if within else {})))

json.dump(cases, open(sys.argv[1], "w"), separators=(",", ":")); used = {o for c in cases for o in c["ops"]}
print(len(cases), "cases,", len(used), "operators, TensorFlow", tf.__version__); print("operators without a case:", sorted(v for v in CODES.values() if v not in used and not v.startswith("STABLEHLO")))
