# Fixtures for three graph optimizations (+ half_linear, for WeightStorage.Half's browser load) that change what the engine executes but must not change results.
#
#   python tools/gen_fusion_reference.py
#
# - erf_gelu: torch's EXACT GELU export (Div, Erf, Add, Mul, Mul) after a Linear, plus the two other association
#   orders torch/other exporters produce. GraphOptimizer.FuseErfGelu must turn each into one Gelu (and the first
#   then folds into the Linear's FusedLinear epilogue).
# - group_norm: a real torch nn.GroupNorm export (Reshape, InstanceNormalization, Shape, Reshape, Mul, Add).
#   GraphOptimizer.FuseGroupNorm must turn it into one GroupNormalization.
# - transpose_view: Transposes that only move size-1 axes (a reshape): one single-consumer intermediate (the
#   executor's zero-copy handoff) and one of a graph input with two consumers (TransposeOperator's native copy).
#
# MEASURED (2026-10-03, Video Depth Anything streaming at 98x168): the three took a forward from 547 to 463
# executed nodes - each node at least one WebGPU dispatch (~25-30 us in a browser).
import json, os
import numpy as np
import onnx
import torch
from onnx import helper, TensorProto, numpy_helper
import onnxruntime as ort

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..",
                                   "SpawnDev.ILGPU.ML.Demo", "wwwroot", "references", "fusion"))
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261003)


def save(name, model, feeds):
    onnx.checker.check_model(model)
    onnx.save(model, os.path.join(OUT, f"{name}.onnx"))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    vals = sess.run(names, feeds)
    ref = {"inputs": {k: dict(shape=list(v.shape), data=v.ravel().tolist()) for k, v in feeds.items()},
           "outputs": {n: dict(shape=list(np.asarray(v).shape), data=np.asarray(v).ravel().tolist()) for n, v in zip(names, vals)}}
    json.dump(ref, open(os.path.join(OUT, f"{name}.json"), "w", encoding="utf-8"))
    print(f"{name:16s} -> {[ (n, np.asarray(v).shape) for n, v in zip(names, vals)]}  ops={sorted(set(n.op_type for n in model.graph.node))}")


def torch_export(module, x, name):
    path = os.path.join(OUT, f"_{name}_tmp.onnx")
    torch.onnx.export(module, (torch.from_numpy(x),), path, input_names=["X"], output_names=["Y"], opset_version=17, dynamo=False)
    m = onnx.load(path)
    os.remove(path)
    return m


# ── erf_gelu: torch's own GELU after a Linear (form A), + forms B and C built by hand on the same input ──
class LinGelu(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(16, 32)
        self.act = torch.nn.GELU()

    def forward(self, x):
        return self.act(self.fc(x))


torch.manual_seed(0)
x = rng.standard_normal((8, 16)).astype(np.float32) * 2
m = torch_export(LinGelu().eval(), x, "erf_gelu")
g = m.graph
c = lambda n, v: g.initializer.append(numpy_helper.from_array(np.array(v, np.float32), n))
c("k_sqrt2", 1.4142135623730951); c("k_rsqrt2", 0.7071067811865476); c("k_one", 1.0); c("k_half", 0.5)
# form B: (x * 0.5) * (1 + erf(x * (1/sqrt2)))  on X directly
g.node.extend([
    helper.make_node("Mul", ["X", "k_rsqrt2"], ["b_d"]), helper.make_node("Erf", ["b_d"], ["b_e"]),
    helper.make_node("Add", ["k_one", "b_e"], ["b_a"]), helper.make_node("Mul", ["X", "k_half"], ["b_h"]),
    helper.make_node("Mul", ["b_h", "b_a"], ["YB"]),
    # form C: x * ((1 + erf(x / sqrt2)) * 0.5)
    helper.make_node("Div", ["X", "k_sqrt2"], ["c_d"]), helper.make_node("Erf", ["c_d"], ["c_e"]),
    helper.make_node("Add", ["c_e", "k_one"], ["c_a"]), helper.make_node("Mul", ["c_a", "k_half"], ["c_m"]),
    helper.make_node("Mul", ["X", "c_m"], ["YC"]),
])
g.output.extend([helper.make_tensor_value_info("YB", TensorProto.FLOAT, [8, 16]),
                 helper.make_tensor_value_info("YC", TensorProto.FLOAT, [8, 16])])
save("erf_gelu", m, {"X": x})

# ── group_norm: a real torch export ──
gn = torch.nn.GroupNorm(8, 32, eps=1e-6)
with torch.no_grad():
    gn.weight.copy_(torch.randn(32)); gn.bias.copy_(torch.randn(32))
xg = rng.standard_normal((1, 32, 5, 7)).astype(np.float32)
save("group_norm", torch_export(gn.eval(), xg, "group_norm"), {"X": xg})

# ── transpose_view: Transposes that move only size-1 axes ──
nodes = [
    helper.make_node("Relu", ["X"], ["xr"]),
    helper.make_node("Transpose", ["xr"], ["t1"], perm=[0, 2, 1, 3]),      # [1,4,1,6] -> [1,1,4,6]: single consumer
    helper.make_node("Neg", ["t1"], ["Y1"]),
    helper.make_node("Transpose", ["X"], ["t2"], perm=[2, 0, 1, 3]),       # graph input, two consumers below
    helper.make_node("Relu", ["t2"], ["Y2"]),
    helper.make_node("Neg", ["t2"], ["Y3"]),
]
tg = helper.make_graph(nodes, "transpose_view",
                       [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4, 1, 6])],
                       [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 1, 4, 6]) for n in ("Y1", "Y2", "Y3")])
tm = helper.make_model(tg, opset_imports=[helper.make_opsetid("", 13)])
tm.ir_version = 8
save("transpose_view", tm, {"X": rng.standard_normal((1, 4, 1, 6)).astype(np.float32)})
# ── half_linear: a Linear whose weight (256x512 fp32 = 512 KB) is far over the browser's 64 KB host-copy guard.
# WeightStorage.Half must stream it JS->GPU and downcast on the GPU; a managed downcast trips the guard.
class LinGeluBig(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(256, 512)
        self.act = torch.nn.GELU()

    def forward(self, x):
        return self.act(self.fc(x))


torch.manual_seed(1)
xh = rng.standard_normal((4, 256)).astype(np.float32)
hl = torch_export(LinGeluBig().eval(), xh, "half_linear")
save("half_linear", hl, {"X": xh})

# ── half_linear_fp16w: the same model with its weights STORED as FP16 (W__fp16 -> Cast(to=FLOAT) -> W; compute stays
# FP32) by tools/onnx-weights-fp16.py - the engine must fold the Cast at load (no per-run Cast) and match onnxruntime.
import importlib.util
_spec = importlib.util.spec_from_file_location("onnx_weights_fp16", os.path.join(os.path.dirname(__file__), "onnx-weights-fp16.py"))
_fp16 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fp16)
_fp16.to_fp16_weights(hl, min_elements=1024)
save("half_linear_fp16w", hl, {"X": xh})
print("wrote", OUT)
# ── silu: Mul(x, Sigmoid(x)) in both operand orders (GraphOptimizer.FuseSiLU -> SiLU), plus a Sigmoid with a second consumer (must stay) ──
nodes = [
    helper.make_node("Sigmoid", ["X"], ["s1"]),
    helper.make_node("Mul", ["X", "s1"], ["Y1"]),                 # fuses
    helper.make_node("Neg", ["X"], ["xn"]),
    helper.make_node("Sigmoid", ["xn"], ["s2"]),
    helper.make_node("Mul", ["s2", "xn"], ["Y2"]),                # fuses (operand order reversed)
    helper.make_node("Relu", ["X"], ["xr"]),
    helper.make_node("Sigmoid", ["xr"], ["s3"]),
    helper.make_node("Mul", ["xr", "s3"], ["Y3"]),                # does NOT fuse: s3 also feeds Y4
    helper.make_node("Add", ["s3", "xr"], ["Y4"]),
]
sg = helper.make_graph(nodes, "silu",
                       [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 8, 5, 5])],
                       [helper.make_tensor_value_info(n, TensorProto.FLOAT, [2, 8, 5, 5]) for n in ("Y1", "Y2", "Y3", "Y4")])
smod = helper.make_model(sg, opset_imports=[helper.make_opsetid("", 13)])
smod.ir_version = 8
xs = (rng.standard_normal((2, 8, 5, 5)) * 6).astype(np.float32)
xs.flat[:4] = [100.0, -100.0, 0.0, -0.0]                          # the tails and signed zero
save("silu", smod, {"X": xs})
# ── sd_attention: the diffusers / SD UNet attention as torch exports it (GraphOptimizer.FuseAttention, then FuseAttentionPackedProjections):
# block A self-attention at head width 40 (the tiled kernels read it in place), block B cross-attention at width 24 (no tiled kernel: the unpack fallback).
# Per-head Reshape via a Concat of [B, -1, H, D] (D computed from the shape), Transpose 0213 (K: 0231), q / k pre-scaled by torch's sqrt(1 / sqrt(D)) chain,
# the output Transpose 0213 -> Reshape [B, -1, H * D] (computed) -> Cast. B = 2.
def sd_attn(nodes, inits, p, xq, xkv, cin_q, cin_kv, H, D, out):
    C = H * D
    inits += [numpy_helper.from_array((rng.standard_normal((cin_q, C)) * 0.2).astype(np.float32), p + "Wq"),
              numpy_helper.from_array((rng.standard_normal((cin_kv, C)) * 0.2).astype(np.float32), p + "Wk"),
              numpy_helper.from_array((rng.standard_normal((cin_kv, C)) * 0.2).astype(np.float32), p + "Wv")]
    def const(name, arr):
        nodes.append(helper.make_node("Constant", [], [p + name], value=numpy_helper.from_array(np.asarray(arr), p + name + "_v")))
        return p + name
    nodes += [helper.make_node("MatMul", [xq, p + "Wq"], [p + "q"]), helper.make_node("MatMul", [xkv, p + "Wk"], [p + "k"]),
              helper.make_node("MatMul", [xkv, p + "Wv"], [p + "v"]),
              helper.make_node("Shape", [xq], [p + "shx"]), helper.make_node("Gather", [p + "shx", const("i0", np.array(0, dtype=np.int64))], [p + "B"], axis=0),
              helper.make_node("Shape", [p + "k"], [p + "shk"]), helper.make_node("Gather", [p + "shk", const("i2", np.array(2, dtype=np.int64))], [p + "Cdim"], axis=0),
              helper.make_node("Div", [p + "Cdim", const("h", np.array(H, dtype=np.int64))], [p + "Dd"]),
              helper.make_node("Cast", [p + "Dd"], [p + "Dc"], to=7), helper.make_node("Cast", [p + "Dc"], [p + "Dc1"], to=7),
              helper.make_node("Unsqueeze", [p + "B", const("ax0", np.array([0], dtype=np.int64))], [p + "Bu"]),
              helper.make_node("Unsqueeze", [p + "Dc1", const("ax0b", np.array([0], dtype=np.int64))], [p + "Du"])]
    shape4 = p + "shape4"
    nodes += [helper.make_node("Concat", [p + "Bu", const("m1", np.array([-1], dtype=np.int64)), const("hh", np.array([H], dtype=np.int64)), p + "Du"], [shape4], axis=0)]
    for t, perm in (("q", [0, 2, 1, 3]), ("k", [0, 2, 3, 1]), ("v", [0, 2, 1, 3])):
        nodes += [helper.make_node("Reshape", [p + t, shape4], [p + t + "r"]), helper.make_node("Transpose", [p + t + "r"], [p + t + "t"], perm=perm)]
    nodes += [helper.make_node("Shape", [p + "qt"], [p + "shq"]),
              helper.make_node("Slice", [p + "shq", const("s0", np.array([-1], dtype=np.int64)), const("s1", np.array([9223372036854775807], dtype=np.int64))], [p + "dlast"]),
              helper.make_node("Cast", [p + "dlast"], [p + "dlf"], to=1), helper.make_node("Sqrt", [p + "dlf"], [p + "sd"]),
              helper.make_node("Div", [const("one", np.array(1.0, dtype=np.float32)), p + "sd"], [p + "inv"]),
              helper.make_node("Cast", [p + "inv"], [p + "invf"], to=1),
              helper.make_node("Sqrt", [p + "invf"], [p + "sq"]), helper.make_node("Mul", [p + "qt", p + "sq"], [p + "qs"]),
              helper.make_node("Sqrt", [p + "invf"], [p + "sk"]), helper.make_node("Mul", [p + "kt", p + "sk"], [p + "ks"]),
              helper.make_node("MatMul", [p + "qs", p + "ks"], [p + "sc"]), helper.make_node("Softmax", [p + "sc"], [p + "pr"], axis=-1),
              helper.make_node("MatMul", [p + "pr", p + "vt"], [p + "av"]), helper.make_node("Transpose", [p + "av"], [p + "avt"], perm=[0, 2, 1, 3]),
              helper.make_node("Mul", [p + "Dc1", const("h2", np.array(H, dtype=np.int64))], [p + "HD"]),
              helper.make_node("Unsqueeze", [p + "HD", const("ax0c", np.array([0], dtype=np.int64))], [p + "HDu"]),
              helper.make_node("Concat", [p + "Bu", const("m1b", np.array([-1], dtype=np.int64)), p + "HDu"], [p + "shape3"], axis=0),
              helper.make_node("Reshape", [p + "avt", p + "shape3"], [p + "o3"]), helper.make_node("Cast", [p + "o3"], [out], to=1)]

nodes, inits = [], []
sd_attn(nodes, inits, "a_", "XA", "XA", 80, 80, 2, 40, "YA")      # self, width 40
sd_attn(nodes, inits, "b_", "XB", "EB", 48, 24, 2, 24, "YB")      # cross, width 24
ag = helper.make_graph(nodes, "sd_attention",
                       [helper.make_tensor_value_info("XA", TensorProto.FLOAT, [2, 36, 80]), helper.make_tensor_value_info("XB", TensorProto.FLOAT, [2, 20, 48]),
                        helper.make_tensor_value_info("EB", TensorProto.FLOAT, [2, 7, 24])],
                       [helper.make_tensor_value_info("YA", TensorProto.FLOAT, [2, 36, 80]), helper.make_tensor_value_info("YB", TensorProto.FLOAT, [2, 20, 48])],
                       initializer=inits)
amod = helper.make_model(ag, opset_imports=[helper.make_opsetid("", 17)])
amod.ir_version = 8
save("sd_attention", amod, {"XA": rng.standard_normal((2, 36, 80)).astype(np.float32), "XB": rng.standard_normal((2, 20, 48)).astype(np.float32),
                            "EB": rng.standard_normal((2, 7, 24)).astype(np.float32)})
# ── geglu: diffusers' GEGLU as torch exports it (GraphOptimizer.FuseGeGLU): proj = Add(bias, MatMul(x, W)); h, gate = chunk(2) as two Slices whose bounds come
# from Shape(proj) (Gather [-1], Add 1, Div 2, Mul 1 / Mul 2: the SD 1.5 export's own constants); torch's erf-GELU on gate; Mul(h, gelu). Block A (2F = 24) fuses;
# block B is the same but its gelu is ALSO a graph output (a second consumer) and must stay.
def geglu(nodes, inits, p, x, cin, width, out):
    inits += [numpy_helper.from_array((rng.standard_normal((cin, width)) * 0.5).astype(np.float32), p + "W"),
              numpy_helper.from_array((rng.standard_normal(width) * 0.1).astype(np.float32), p + "b")]
    def const(name, arr):
        nodes.append(helper.make_node("Constant", [], [p + name], value=numpy_helper.from_array(np.asarray(arr), p + name + "_v")))
        return p + name
    nodes += [helper.make_node("MatMul", [x, p + "W"], [p + "mm"]), helper.make_node("Add", [p + "b", p + "mm"], [p + "proj"]),
              helper.make_node("Shape", [p + "proj"], [p + "sh"]),
              helper.make_node("Gather", [p + "sh", const("ax", np.array([-1], dtype=np.int64))], [p + "n"], axis=0),
              helper.make_node("Add", [p + "n", const("c1", np.array([1], dtype=np.int64))], [p + "n1"]),
              helper.make_node("Div", [p + "n1", const("c2", np.array([2], dtype=np.int64))], [p + "hf"]),
              helper.make_node("Mul", [p + "hf", const("c3", np.array([1], dtype=np.int64))], [p + "e0"]),
              helper.make_node("Slice", [p + "proj", const("z", np.array([0], dtype=np.int64)), p + "e0", p + "ax"], [p + "h"]),
              helper.make_node("Mul", [p + "hf", const("c4", np.array([2], dtype=np.int64))], [p + "e1"]),
              helper.make_node("Slice", [p + "proj", p + "e0", p + "e1", p + "ax"], [p + "g"]),
              helper.make_node("Div", [p + "g", const("s2", np.array(1.4142135381698608, dtype=np.float32))], [p + "gd"]),
              helper.make_node("Erf", [p + "gd"], [p + "ge"]),
              helper.make_node("Add", [p + "ge", const("one", np.array(1.0, dtype=np.float32))], [p + "ga"]),
              helper.make_node("Mul", [p + "g", p + "ga"], [p + "gm"]),
              helper.make_node("Mul", [p + "gm", const("half", np.array(0.5, dtype=np.float32))], [p + "gelu"]),
              helper.make_node("Mul", [p + "h", p + "gelu"], [out])]

nodes, inits = [], []
geglu(nodes, inits, "a_", "X", 16, 24, "YA")
geglu(nodes, inits, "b_", "X", 16, 24, "YB")
gg = helper.make_graph(nodes, "geglu", [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 10, 16])],
                       [helper.make_tensor_value_info("YA", TensorProto.FLOAT, [2, 10, 12]), helper.make_tensor_value_info("YB", TensorProto.FLOAT, [2, 10, 12]),
                        helper.make_tensor_value_info("b_gelu", TensorProto.FLOAT, [2, 10, 12])],
                       initializer=inits)
gmod = helper.make_model(gg, opset_imports=[helper.make_opsetid("", 17)])
gmod.ir_version = 8
xg = (rng.standard_normal((2, 10, 16)) * 2).astype(np.float32)
save("geglu", gmod, {"X": xg})
