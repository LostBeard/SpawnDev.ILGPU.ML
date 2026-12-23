# Fixtures for ONNX's quantized operators, checked by MLTestBase.QuantizedOperatorTests against ONNX Runtime's results.
#
#   py -3.13 tools/gen_quantized_reference.py
#
# Every model takes a float X, quantizes it, runs one quantized operator and gives its integer output (Q) and the same as floats (Y). ONNX Runtime computes with integers, our engine with float32: inputs are drawn
# until no result lies so near a half that a scale 1e-5 larger or smaller rounds it the other way: there the two may differ. That some values reach each end of a range is asserted at the end.
import json, os
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T
import onnxruntime as ort

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "SpawnDev.ILGPU.ML.Demo", "wwwroot", "references", "quantized")); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261222)
RANGE = {np.dtype(np.uint8): (0, 255), np.dtype(np.int8): (-128, 127), np.dtype(np.uint16): (0, 65535), np.dtype(np.int16): (-32768, 32767)}
TYPE = {np.dtype(np.uint8): T.UINT8, np.dtype(np.int8): T.INT8, np.dtype(np.uint16): T.UINT16, np.dtype(np.int16): T.INT16}
f32 = lambda v: np.asarray(v, np.float32)

def build(name, shape, xs, xz, op, consts, y_type, y_axis_scale, opset=21, ms=False, attrs={}, inputs=None, spread=1.0, nudge="ys"):
    """X -> QuantizeLinear(xs, xz) -> op(inputs) -> Q -> DequantizeLinear -> Y"""
    ys, yz = y_axis_scale
    init = [numpy_helper.from_array(f32(xs), "xs"), numpy_helper.from_array(xz, "xz"), numpy_helper.from_array(f32(ys), "ys"), numpy_helper.from_array(np.asarray(yz, y_type), "yz")]
    init += [numpy_helper.from_array(v, k) for k, v in consts.items()]
    nodes = [helper.make_node("QuantizeLinear", ["X", "xs", "xz"], ["xq"]), helper.make_node(op, inputs, ["Q"], domain="com.microsoft" if ms else "", **attrs), helper.make_node("DequantizeLinear", ["Q", "ys", "yz"], ["Y"])]
    g = helper.make_graph(nodes, name, [helper.make_tensor_value_info("X", T.FLOAT, shape)], [helper.make_tensor_value_info("Q", TYPE[np.dtype(y_type)], None), helper.make_tensor_value_info("Y", T.FLOAT, None)], init)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)] + ([helper.make_opsetid("com.microsoft", 1)] if ms else []), ir_version=10)
    save(name, m, shape, xs, spread, np.dtype(y_type), nudge=nudge)

def session(m):
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL; so.intra_op_num_threads = 1
    return ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])

def shifted(m, scale, factor):
    m = onnx.ModelProto.FromString(m.SerializeToString())
    for t in m.graph.initializer:
        if t.name == scale: t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t) * np.float32(factor), scale))
    return session(m)

ends = {}
def save(name, m, shape, xs, spread, y_type, scale="ys", nudge=None):
    s = session(m); near = [shifted(m, nudge or scale, 1 - 1e-5), shifted(m, nudge or scale, 1 + 1e-5)]
    for tries in range(1, 2001):
        x = f32(rng.uniform(-1, 1, shape) * 127 * np.max(xs) * spread)
        if scale == "ys":           # X's own rounding
            for _ in range(50):
                v = x.astype(np.float64) / np.float64(f32(xs)); bad = np.abs(v - np.floor(v) - .5) < 1e-3
                if not bad.any(): break
                x[bad] *= np.float32(.99)
            assert not bad.any()
        q, y = s.run(["Q", "Y"], {"X": x})
        if all((n.run(["Q"], {"X": x})[0] == q).all() for n in near): break
    else: raise SystemExit(f"{name}: no draw without a value near a half")
    lo, hi = RANGE[y_type]; low, high = int((q == lo).sum()), int((q == hi).sum()); e = ends.setdefault(str(y_type), [0, 0]); e[0] += low; e[1] += high
    print(f"{name:16s} Q {q.dtype} {list(q.shape)} {q.min()}..{q.max()}, {low} at the lower end, {high} at the upper, {len(np.unique(q))} different values, draw {tries}")
    assert q.dtype == y_type and len(np.unique(q)) > 3, name
    onnx.save(m, os.path.join(OUT, name + ".onnx"))
    json.dump({"inputs": {"X": dict(shape=list(x.shape), data=x.ravel().tolist())}, "outputs": {"Q": dict(shape=list(q.shape), data=q.ravel().tolist()), "Y": dict(shape=list(y.shape), data=y.ravel().tolist())}}, open(os.path.join(OUT, name + ".json"), "w"))

i8, u8 = np.int8, np.uint8
W = lambda shape, t=i8: rng.integers(-127 if t == i8 else 0, 128 if t == i8 else 256, shape).astype(t)
z = lambda v, t: np.asarray(v, t)
odd = lambda v: v * 1.0137          # scales without a short binary form: results do not fall on halves

# QLinearConv: plain with a zero point; groups, dilations, unequal pads and strides, a scale a channel, a bias; uint8 in, int8 out
conv = ["xq", "xs", "xz", "w", "ws", "wz", "ys", "yz"]
build("qconv_plain", [1, 3, 9, 8], odd(.02), z(131, u8), "QLinearConv", dict(w=W((4, 3, 3, 3), u8), ws=f32(odd(.01)), wz=z(120, u8)), u8, (odd(.11), 117), inputs=conv)
build("qconv_group", [2, 4, 11, 10], odd(.03), z(-7, i8), "QLinearConv", dict(w=W((8, 2, 3, 2)), ws=f32(odd(np.linspace(.004, .03, 8))), wz=np.zeros(8, i8), b=rng.integers(-9000, 9000, 8).astype(np.int32)), i8, (odd(.09), 5),
      attrs=dict(group=2, dilations=[2, 1], pads=[1, 0, 2, 1], strides=[1, 2]), inputs=conv + ["b"])
build("qconv_depthwise", [1, 6, 8, 8], odd(.05), z(3, i8), "QLinearConv", dict(w=W((6, 1, 3, 3)), ws=f32(odd(np.linspace(.002, .02, 6))), wz=np.zeros(6, i8)), i8, (odd(.02), -20), attrs=dict(group=6, pads=[1, 1, 1, 1]), inputs=conv)     # most values at the ends
# QLinearMatMul: a batch, a scale a column of b
mat = ["xq", "xs", "xz", "b", "bs", "bz", "ys", "yz"]
build("qmatmul_batch", [3, 5, 16], odd(.02), z(99, u8), "QLinearMatMul", dict(b=W((16, 7)), bs=f32(odd(.015)), bz=z(4, i8)), u8, (odd(.07), 128), inputs=mat)
build("qmatmul_columns", [6, 16], odd(.02), z(-3, i8), "QLinearMatMul", dict(b=W((16, 7)), bs=f32(odd(np.linspace(.005, .03, 7))), bz=np.zeros(7, i8)), i8, (odd(.06), 11), inputs=mat)
# ONNX Runtime's own
two = ["xq", "xs", "xz", "c", "cs", "cz", "ys", "yz"]; one = ["xq", "xs", "xz", "ys", "yz"]
build("qadd", [2, 3, 5], odd(.02), z(9, i8), "QLinearAdd", dict(c=W((3, 1)), cs=f32(odd(.03)), cz=z(-5, i8)), i8, (odd(.031), 2), ms=True, inputs=two)
build("qmul", [2, 3, 5], odd(.02), z(9, u8), "QLinearMul", dict(c=W((5,), u8), cs=f32(odd(.03)), cz=z(100, u8)), u8, (odd(.05), 140), ms=True, inputs=two, spread=.7)
build("qsigmoid", [4, 9], odd(.05), z(0, i8), "QLinearSigmoid", {}, i8, (odd(1 / 256), -128), ms=True, inputs=one)
build("qleakyrelu", [4, 9], odd(.05), z(10, u8), "QLinearLeakyRelu", {}, u8, (odd(.03), 60), ms=True, attrs=dict(alpha=.13), inputs=one)
build("qavgpool", [1, 3, 8, 8], odd(.05), z(10, u8), "QLinearAveragePool", {}, u8, (odd(.021), 120), ms=True, attrs=dict(kernel_shape=[3, 2], strides=[2, 1], pads=[1, 0, 1, 0]), inputs=one)
build("qglobalavgpool", [2, 9, 4, 4], odd(.05), z(10, u8), "QLinearGlobalAveragePool", {}, u8, (odd(.006), 120), ms=True, inputs=one)
build("qconcat", [2, 3, 4], odd(.05), z(10, u8), "QLinearConcat", dict(c=W((2, 2, 4), u8), cs=f32(odd(.02)), cz=z(77, u8)), u8, (odd(.043), 130), ms=True, attrs=dict(axis=1), inputs=["ys", "yz", "xq", "xs", "xz", "c", "cs", "cz"])

# 1/256 is what ONNX Runtime's quantizer gives every softmax. Its QLinearSoftmax multiplies by floor(1 / scale), so at any other scale it is not the softmax rounded (14,472 values at each of 5 scales, 2026-12-23); ours is.
# For the same reason the input's scale is nudged here: floor(1 / scale) of a scale just above 1/256 is 255.
build("qsoftmax", [3, 4, 6], odd(.03), z(5, i8), "QLinearSoftmax", {}, i8, (1 / 256, -128), ms=True, attrs=dict(axis=-1, opset=13), inputs=one, nudge="xs")
build("qwhere", [3, 4], odd(.05), z(10, u8), "QLinearWhere", dict(where=rng.integers(0, 2, (3, 4)).astype(bool), c=W((4,), u8), cs=f32(odd(.02)), cz=z(77, u8)), u8, (odd(.043), 130), ms=True, inputs=["where", "xq", "xs", "xz", "c", "cs", "cz", "ys", "yz"])

# QuantizeLinear / DequantizeLinear alone: a scale an index of an axis (not the last), blocks along an axis, int16
def pair(name, shape, scale, zero, attrs):
    t = zero.dtype
    g = helper.make_graph([helper.make_node("QuantizeLinear", ["X", "s", "z"], ["Q"], **attrs), helper.make_node("DequantizeLinear", ["Q", "s", "z"], ["Y"], **attrs)], name, [helper.make_tensor_value_info("X", T.FLOAT, shape)],
                          [helper.make_tensor_value_info("Q", TYPE[t], None), helper.make_tensor_value_info("Y", T.FLOAT, None)], [numpy_helper.from_array(f32(scale), "s"), numpy_helper.from_array(zero, "z")])
    save(name, helper.make_model(g, opset_imports=[helper.make_opsetid("", 21)], ir_version=10), shape, scale, 1.1, t, "s")
pair("q_axis0", [5, 3, 4], odd(np.linspace(.01, .09, 5)), np.arange(-2, 3).astype(i8), dict(axis=0))
pair("q_axis1", [2, 6, 3, 4], odd(np.linspace(.01, .09, 6)), np.arange(100, 160, 10).astype(u8), dict(axis=1))
pair("q_blocks", [3, 10, 2], odd(rng.uniform(.02, .09, (3, 3, 2))), rng.integers(-9, 9, (3, 3, 2)).astype(i8), dict(axis=1, block_size=4))
pair("q_int16", [4, 25], odd(.0007), z(-1200, np.int16), {})
# weights stored in 4 bits, two to a byte: signed in blocks with a scale each, unsigned with zero points of 4 bits; an odd count of them
def four(name, t, lo, hi, zero):
    v = rng.integers(lo, hi + 1, (9, 5)); init = [helper.make_tensor("w", t, [9, 5], v.ravel().tolist()), numpy_helper.from_array(f32(odd(rng.uniform(.03, .2, (3, 5)))), "ws"), numpy_helper.from_array(f32(odd(.05)), "ys"), numpy_helper.from_array(z(3, i8), "yz")]
    if zero: init.append(helper.make_tensor("wz", t, [3, 5], rng.integers(lo, hi + 1, 15).tolist()))
    nodes = [helper.make_node("DequantizeLinear", ["w", "ws"] + (["wz"] if zero else []), ["wf"], axis=0, block_size=3), helper.make_node("MatMul", ["X", "wf"], ["y"]), helper.make_node("QuantizeLinear", ["y", "ys", "yz"], ["Q"]), helper.make_node("DequantizeLinear", ["Q", "ys", "yz"], ["Y"])]
    g = helper.make_graph(nodes, name, [helper.make_tensor_value_info("X", T.FLOAT, [4, 9])], [helper.make_tensor_value_info("Q", T.INT8, None), helper.make_tensor_value_info("Y", T.FLOAT, None)], init)
    save(name, helper.make_model(g, opset_imports=[helper.make_opsetid("", 21)], ir_version=10), [4, 9], odd(.05), .5, np.dtype(i8))
four("q_int4", T.INT4, -8, 7, False); four("q_uint4", T.UINT4, 0, 15, True)
assert all(min(ends[str(np.dtype(t))]) > 0 for t in (i8, u8)), ends
