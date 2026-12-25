"""gen_onnx_node_tests.py OUT.zip : the ONNX standard's own test of every operator (onnx.backend.test.case.node, Apache-2.0), in one file for MLTestBase.OnnxNodeTests.

The zip holds index.json (per case: name, operators, tolerances, the model and the one with its integer inputs as constants, inputs and outputs as [name, ONNX element type, shape, first value, count]), models.bin and values.bin (fp32: the engine computes in fp32,
whatever the declared type). Left out, and counted per reason: strings, sequences and optionals as inputs or outputs, complex numbers, and values fp32 cannot hold. Needs: pip install onnx pillow
"""
import collections, io, json, sys, warnings, zipfile
warnings.filterwarnings("ignore")
import numpy as np, onnx
from onnx import TensorProto, numpy_helper
from onnx.backend.test.case.node import collect_testcases

MOST = 20_000                                   # values in one case
left = collections.Counter(); index = []; models = io.BytesIO(); values = io.BytesIO(); count = 0


def operators(graph, into):
    for n in graph.node:
        if n.op_type != "Constant": into.add((n.domain + "." if n.domain else "") + n.op_type)
        for a in n.attribute:
            if a.HasField("g"): operators(a.g, into)
    return into


def plain(value_info, v):
    """(ONNX type, array) or a reason why not"""
    kind = value_info.type.WhichOneof("value")
    if kind != "tensor_type": return kind.replace("_type", "") + " as input or output"
    t = value_info.type.tensor_type.elem_type
    if isinstance(v, TensorProto): v = numpy_helper.to_array(v)
    if isinstance(v, (list, tuple)): return "sequence as input or output"
    if v is None: return "absent optional"
    v = np.asarray(v)
    if v.dtype.kind in "OUS" or t == TensorProto.STRING: return "strings"
    if v.dtype.kind == "c": return "complex numbers"
    f = v.astype(np.float32)
    if v.dtype.kind in "iu" and not np.array_equal(f.astype(np.float64), v.astype(np.float64)): return "integers fp32 cannot hold"
    if v.dtype == np.float64 and np.isfinite(v).all() and not np.isfinite(f).all(): return "doubles fp32 cannot hold"
    return t, f


for case in sorted(collect_testcases(None), key=lambda c: c.name):
    model = case.model; sets = []; why = None
    for ins, outs in case.data_sets:
        entry = []
        for infos, vs in ((model.graph.input, ins), (model.graph.output, outs)):
            row = []
            for info, v in zip(infos, vs):
                p = plain(info, v)
                if isinstance(p, str): why = p; break
                row.append((info.name, int(p[0]), list(p[1].shape), p[1]))
            if why: break
            entry.append(row)
        if why: break
        sets.append(entry)
    if not why and sum(r[3].size for s in sets for rows in s for r in rows) > MOST: why = f"more than {MOST} values"
    if why: left[why] += 1; continue
    packed = []
    for s in sets:
        packed.append([])
        for rows in s:
            packed[-1].append([])
            for name, t, shape, v in rows:
                packed[-1][-1].append([name, t, shape, count, int(v.size)]); values.write(v.astype("<f4").tobytes()); count += v.size
    m = model.SerializeToString(); at = [models.tell(), len(m)]; models.write(m); fixed = None
    # The standard gives every input at run time, also a Reshape's shape or a Slice's starts. Real models have those as constants: the same case with every integer input behind the first as one.
    if len(case.data_sets) == 1:
        copy = onnx.ModelProto(); copy.CopyFrom(model); g = copy.graph; kept = []
        for k, (info, v) in enumerate(zip(model.graph.input, case.data_sets[0][0])):
            if k > 0 and info.type.tensor_type.elem_type in (TensorProto.INT64, TensorProto.INT32, TensorProto.BOOL):
                g.initializer.append(numpy_helper.from_array(np.asarray(numpy_helper.to_array(v) if isinstance(v, TensorProto) else v), info.name))
            else: kept.append(info)
        if len(kept) < len(model.graph.input):
            del g.input[:]; g.input.extend(kept); m = copy.SerializeToString(); fixed = [models.tell(), len(m)]; models.write(m)
    index.append(dict(name=case.name, ops=sorted(operators(model.graph, set())), rtol=case.rtol, atol=case.atol, model=at, fixed=fixed, sets=packed))

with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for name, data in (("index.json", json.dumps(dict(onnx=onnx.__version__, cases=index), separators=(",", ":")).encode()), ("models.bin", models.getvalue()), ("values.bin", values.getvalue())):
        info = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)); info.compress_type = zipfile.ZIP_DEFLATED; z.writestr(info, data)
print(f"ONNX {onnx.__version__}: {len(index)} cases with {len({o for c in index for o in c['ops']})} operators, {sum(1 for c in index if c['fixed'])} also with constants; left out:", dict(left))
