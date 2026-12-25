"""gen_ort_node_tests.py OUT.zip : ONNX Runtime's own operators (domain com.microsoft), one model an operator and variant, with the outputs ONNX Runtime's CPU version computes.

Same format as gen_onnx_node_tests.py writes, for MLTestBase.OnnxNodeTests. NaN in an output stands for any value: ONNX Runtime leaves some elements undefined. Inputs are drawn from a fixed seed. A case that ONNX Runtime refuses is an error here: it would test nothing.
Needs: pip install onnx onnxruntime
"""
import io, json, sys, zipfile
import numpy as np, onnx, onnxruntime as ort
from onnx import TensorProto, helper as h, numpy_helper

ort.set_default_logger_severity(4)
MS = "com.microsoft"
rng = np.random.default_rng(20261225)
index = []; models = io.BytesIO(); values = io.BytesIO(); compared = 0; count = 0; refused = []


def normal(*shape, scale=1.0): return (rng.standard_normal(shape) * scale).astype(np.float32)
def ints(low, high, *shape, dtype=np.int64): return rng.integers(low, high, shape, dtype=dtype)


def add(name, op, inputs, outputs=1, const=(), domain=MS, rtol=1e-3, atol=1e-5, undefined=None, instead=None, exact=None, **attrs):
    """inputs: name -> array or None (left out); const: the names of those that are constants of the model; instead: the right results, where ONNX Runtime has a fault or no such operator; exact: the right results where it only comes near them (it rounds activations to 8 bits in some products); outputs: how many, or a list of names with "" for one that is left out"""
    global count
    names = [f"out{i}" for i in range(outputs)] if isinstance(outputs, int) else outputs
    used = [k if v is not None else "" for k, v in inputs.items()]
    while used and not used[-1]: used.pop()
    node = h.make_node(op, used, names, domain=domain, **attrs)
    given = {k: np.asarray(v) for k, v in inputs.items() if v is not None}; live = {k: v for k, v in given.items() if k not in const}
    info = [h.make_tensor_value_info(k, h.np_dtype_to_tensor_dtype(v.dtype), v.shape) for k, v in live.items()]
    out = [h.make_tensor_value_info(n, TensorProto.FLOAT, None) if n == "qk" else h.make_empty_tensor_value_info(n) for n in names if n]        # the type of attention's scores is not inferred
    model = h.make_model(h.make_graph([node], name, info, out, [numpy_helper.from_array(given[k], k) for k in const if k in given]), opset_imports=[h.make_opsetid("", 21), h.make_opsetid(MS, 1)], ir_version=10)
    try:
        # ONNX Runtime's fusions would replace the operator under test
        options = ort.SessionOptions(); options.log_severity_level = 4; options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL; options.intra_op_num_threads = 1
        results = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"]).run(None, live) if instead is None else instead
        if exact is not None: check_near(results, exact, name, .03); results = exact
        if undefined: undefined(results)
    except Exception as e: refused.append(f"{name}: {str(e).splitlines()[0][:300]}"); return None
    del model.graph.output[:]
    model.graph.output.extend(h.make_tensor_value_info(n, h.np_dtype_to_tensor_dtype(r.dtype), r.shape) for n, r in zip([n for n in names if n], results))
    packed = []
    for rows in ([(k, v) for k, v in live.items()], list(zip([n for n in names if n], results))):
        packed.append([])
        for k, v in rows:
            f = v.astype(np.float32)
            if v.dtype.kind in "iu" and not np.array_equal(f.astype(np.float64), v.astype(np.float64)): refused.append(f"{name}: {k} has whole numbers fp32 cannot hold"); return None
            packed[-1].append([k, int(h.np_dtype_to_tensor_dtype(v.dtype)), list(v.shape), count, int(v.size)]); values.write(f.astype("<f4").tobytes()); count += v.size
    m = model.SerializeToString(); at = [models.tell(), len(m)]; models.write(m)
    index.append(dict(name=name, ops=[(domain + "." if domain else "") + op], rtol=rtol, atol=atol, model=at, fixed=None, sets=[packed], **(dict(any=1) if undefined else {})))
    return results


# ── Activations and normalisations ──
x = normal(2, 5, 8); skip = normal(2, 5, 8); gamma = normal(8) + 1; beta = normal(8, scale=.3); bias = normal(8, scale=.3)
add("bias_gelu", "BiasGelu", dict(A=x, B=bias)); add("fast_gelu", "FastGelu", dict(X=x * 3)); add("fast_gelu_bias", "FastGelu", dict(X=x, bias=bias))
add("quick_gelu", "QuickGelu", dict(X=x), alpha=1.702); add("quick_gelu_default", "QuickGelu", dict(X=x)); add("gelu", "Gelu", dict(X=x * 2))
add("skip_layer_norm", "SkipLayerNormalization", dict(input=x, skip=skip, gamma=gamma, beta=beta), epsilon=1e-5)
add("skip_layer_norm_no_beta", "SkipLayerNormalization", dict(input=x, skip=skip, gamma=gamma), epsilon=1e-5)
add("skip_layer_norm_bias_sum", "SkipLayerNormalization", dict(input=x, skip=skip, gamma=gamma, beta=beta, bias=bias), ["out", "", "", "sum"], epsilon=1e-12)
add("skip_layer_norm_skip_1st", "SkipLayerNormalization", dict(input=x, skip=skip[:1], gamma=gamma, beta=beta), epsilon=1e-5)
add("skip_layer_norm_skip_2d", "SkipLayerNormalization", dict(input=x, skip=skip[0], gamma=gamma, beta=beta), epsilon=1e-5)
add("skip_simplified_layer_norm", "SkipSimplifiedLayerNormalization", dict(input=x, skip=skip, gamma=gamma), epsilon=1e-6)
add("skip_simplified_layer_norm_sum", "SkipSimplifiedLayerNormalization", dict(input=x, skip=skip, gamma=gamma), ["out", "", "", "sum"], epsilon=1e-6)
add("simplified_layer_norm", "SimplifiedLayerNormalization", dict(X=x, scale=gamma), domain="", axis=-1, epsilon=1e-6, stash_type=1)
words = normal(20, 8); places = normal(9, 8); kinds = normal(2, 8); ids = ints(0, 20, 2, 5, dtype=np.int32); segs = ints(0, 2, 2, 5, dtype=np.int32); mask = np.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], np.int32)
embed = dict(input_ids=ids, segment_ids=segs, word_embedding=words, position_embedding=places, segment_embedding=kinds, gamma=gamma, beta=beta)
add("embed_layer_norm", "EmbedLayerNormalization", embed, 2, epsilon=1e-5); add("embed_layer_norm_mask", "EmbedLayerNormalization", {**embed, "mask": mask}, 2, epsilon=1e-5)
add("embed_layer_norm_no_segment", "EmbedLayerNormalization", {**embed, "segment_ids": None, "segment_embedding": None}, 2, epsilon=1e-5)
add("embed_layer_norm_positions_sum", "EmbedLayerNormalization", {**embed, "mask": mask, "position_ids": ints(0, 9, 2, 5, dtype=np.int32)}, 3, epsilon=1e-5, mask_index_type=1)

# ── Products ──
a = normal(2, 3, 4, 5); b = normal(2, 3, 5, 6)
add("fused_matmul", "FusedMatMul", dict(A=a, B=b), alpha=.5); add("fused_matmul_ta", "FusedMatMul", dict(A=a.swapaxes(2, 3).copy(), B=b), transA=1); add("fused_matmul_tb", "FusedMatMul", dict(A=a, B=b.swapaxes(2, 3).copy()), transB=1, alpha=2.0)
add("fused_matmul_ta_tb", "FusedMatMul", dict(A=a.swapaxes(2, 3).copy(), B=b.swapaxes(2, 3).copy()), transA=1, transB=1); add("fused_matmul_broadcast", "FusedMatMul", dict(A=a, B=b[:1, 0].swapaxes(1, 2).copy()), transB=1)
add("fused_matmul_batch_a", "FusedMatMul", dict(A=normal(4, 2, 3, 5), B=b), transBatchA=1); add("fused_matmul_batch_b", "FusedMatMul", dict(A=a, B=normal(5, 2, 3, 6)), transBatchB=1)
add("fused_matmul_batch_a_ta", "FusedMatMul", dict(A=normal(5, 2, 3, 4), B=b), transBatchA=1, transA=1)
add("fused_matmul_vector", "FusedMatMul", dict(A=normal(5), B=b), alpha=.25); add("transpose_matmul", "TransposeMatMul", dict(A=a, B=b.swapaxes(2, 3).copy()), transB=1, alpha=.7)
g = [normal(3, 4), normal(4, 5), normal(5)]
for act, more in (("Relu", {}), ("LeakyRelu", dict(activation_alpha=.1)), ("Sigmoid", {}), ("Tanh", {})): add(f"fused_gemm_{act.lower()}", "FusedGemm", dict(A=g[0], B=g[1], C=g[2]), activation=act, alpha=.5, beta=2.0, **more)
add("fused_gemm_ta_tb", "FusedGemm", dict(A=g[0].T.copy(), B=g[1].T.copy(), C=g[2]), activation="Relu", transA=1, transB=1)
ci = normal(1, 4, 7, 7); cw = normal(6, 4, 3, 3); cb = normal(6)
for act, params in (("Relu", None), ("LeakyRelu", [.2]), ("Clip", [-.5, .8]), ("HardSigmoid", [.2, .5]), ("Sigmoid", None), ("Tanh", None)):
    add(f"fused_conv_{act.lower()}", "FusedConv", dict(X=ci, W=cw, B=cb), activation=act, pads=[1, 1, 1, 1], strides=[2, 2], kernel_shape=[3, 3], **(dict(activation_params=params) if params else {}))
add("fused_conv_sum", "FusedConv", dict(X=ci, W=cw, B=cb, Z=normal(1, 6, 7, 7)), activation="Relu", pads=[1, 1, 1, 1], kernel_shape=[3, 3])


# ── Weights of a few bits ──
def nbits(name, K, N, bits, block, zero=None, bias=False, lead=(2, 3), **attrs):
    blocks = -(-K // block); inputs = dict(A=normal(*lead, K), B=ints(0, 256, N, blocks, block * bits // 8, dtype=np.uint8), scales=np.abs(normal(N, blocks, scale=.1)) + .01)
    inputs["zero_points"] = None if zero is None else ints(0, 256, N, (blocks * bits + 7) // 8, dtype=np.uint8) if zero == "packed" else (np.round(np.abs(normal(N, blocks)) * 3)).astype(np.float32)
    inputs["group_idx"] = None; inputs["bias"] = normal(N) if bias else None
    if bias is False: del inputs["bias"], inputs["group_idx"]
    if zero is None and not bias: del inputs["zero_points"]
    add(name, "MatMulNBits", inputs, const=("B", "scales", "zero_points", "bias"), K=K, N=N, bits=bits, block_size=block, **attrs)


nbits("nbits_4_32", 64, 24, 4, 32); nbits("nbits_4_32_zero", 64, 24, 4, 32, "packed"); nbits("nbits_4_32_level4", 64, 24, 4, 32, accuracy_level=1); nbits("nbits_4_128_odd", 200, 7, 4, 128, "packed"); nbits("nbits_4_16_bias", 48, 9, 4, 16, "packed", True)
nbits("nbits_4_64_partial", 70, 11, 4, 64); nbits("nbits_4_32_float_zero", 64, 8, 4, 32, "float"); nbits("nbits_8_32", 64, 24, 8, 32); nbits("nbits_8_32_zero_bias", 80, 5, 8, 32, "packed", True); nbits("nbits_2_32", 64, 12, 2, 32); nbits("nbits_2_64_zero", 128, 12, 2, 64, "packed")
nbits("nbits_4_32_row", 96, 40, 4, 32, lead=(1, 1)); nbits("nbits_4_32_2d", 96, 40, 4, 32, "packed", lead=(6,)); nbits("nbits_4_256", 512, 3, 4, 256, "packed")
for bits, dt in ((8, np.uint8), (4, np.uint8), (2, np.uint8)):
    rows, wide, block = 10, 64, 32; per = 8 // bits; table = dict(data=ints(0, 256, rows, wide // per, dtype=dt), indices=ints(0, rows, 2, 3), scales=np.abs(normal(rows, wide // block, scale=.1)) + .01)
    add(f"gather_block_quantized_{bits}", "GatherBlockQuantized", table, const=("data", "scales"), bits=bits, block_size=block, gather_axis=0, quantize_axis=1)
    add(f"gather_block_quantized_{bits}_zero", "GatherBlockQuantized", {**table, "zero_points": ints(0, 256, rows, -(-(wide // block) // per), dtype=dt)}, const=("data", "scales", "zero_points"), bits=bits, block_size=block, gather_axis=0, quantize_axis=1)
add("gather_block_quantized_negative", "GatherBlockQuantized", {**table, "indices": np.array([[-1, 0], [3, -10]])}, const=("data", "scales"), bits=2, block_size=32, gather_axis=0, quantize_axis=1)
qa = ints(0, 256, 3, 4, dtype=np.uint8); qb = ints(-128, 128, 4, 5, dtype=np.int8); one = lambda v, t=np.float32: np.array(v, t)
add("matmul_integer_to_float", "MatMulIntegerToFloat", dict(A=qa, B=qb, a_scale=one(.02), b_scale=one(.03), a_zero_point=one(120, np.uint8), b_zero_point=one(3, np.int8), bias=normal(5)))
add("matmul_integer_to_float_columns", "MatMulIntegerToFloat", dict(A=qa, B=qb, a_scale=one(.02), b_scale=np.abs(normal(5)) + .01, a_zero_point=one(120, np.uint8), b_zero_point=ints(-9, 9, 5, dtype=np.int8)))
add("matmul_integer_to_float_plain", "MatMulIntegerToFloat", dict(A=qa, B=qb, a_scale=one(.02), b_scale=one(.03)))
add("dynamic_quantize_matmul", "DynamicQuantizeMatMul", dict(A=normal(3, 4), B=qb, b_scale=one(.03), b_zero_point=one(2, np.int8), bias=normal(5)), atol=1e-4); add("dynamic_quantize_matmul_plain", "DynamicQuantizeMatMul", dict(A=normal(3, 4), B=qb, b_scale=one(.03)), atol=1e-4)

# ── Rotary positions ──
angle = np.outer(np.arange(16), 1 / 10000 ** (np.arange(0, 8, 2) / 8)); cos = np.cos(angle).astype(np.float32); sin = np.sin(angle).astype(np.float32); q3 = normal(2, 5, 16); q4 = normal(2, 2, 5, 8); at2 = np.array([[0, 1, 2, 3, 4], [3, 4, 5, 6, 7]])
add("rotary_3d", "RotaryEmbedding", dict(input=q3, position_ids=np.array([2]), cos_cache=cos, sin_cache=sin)); add("rotary_3d_positions", "RotaryEmbedding", dict(input=q3, position_ids=at2, cos_cache=cos, sin_cache=sin))
add("rotary_4d_interleaved", "RotaryEmbedding", dict(input=q4, position_ids=at2, cos_cache=cos, sin_cache=sin), interleaved=1); add("rotary_4d", "RotaryEmbedding", dict(input=q4, position_ids=np.array([0]), cos_cache=cos, sin_cache=sin))
add("rotary_partial", "RotaryEmbedding", dict(input=normal(2, 5, 24), position_ids=at2, cos_cache=cos, sin_cache=sin), num_heads=2, rotary_embedding_dim=8); add("rotary_scale", "RotaryEmbedding", dict(input=q3, position_ids=at2, cos_cache=cos, sin_cache=sin), scale=2.0)

# ── Attention ──
B, S, H, D, W = 2, 5, 2, 8, 16
att = dict(input=normal(B, S, 12), weights=normal(12, 3 * W, scale=.4), bias=normal(3 * W, scale=.3)); raw = np.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], np.int32)
add("attention", "Attention", att, num_heads=H); add("attention_no_bias", "Attention", dict(input=att["input"], weights=att["weights"]), num_heads=H); add("attention_unidirectional", "Attention", att, num_heads=H, unidirectional=1)
add("attention_mask_ends", "Attention", {**att, "mask_index": np.array([3, 5], np.int32)}, num_heads=H); add("attention_mask_ends_starts", "Attention", {**att, "mask_index": np.array([5, 4, 1, 0], np.int32)}, num_heads=H)
add("attention_mask_2d", "Attention", {**att, "mask_index": raw}, num_heads=H); add("attention_mask_3d", "Attention", {**att, "mask_index": np.tril(np.ones((B, S, S), np.int32))}, num_heads=H, mask_filter_value=-5000.0)
past = normal(2, B, H, 3, D); longer = np.concatenate([np.ones((B, 3), np.int32), raw], 1)
add("attention_past", "Attention", {**att, "mask_index": None, "past": past}, 2, num_heads=H, unidirectional=1); add("attention_past_mask", "Attention", {**att, "mask_index": longer, "past": past}, 2, num_heads=H, unidirectional=1); add("attention_present", "Attention", att, 2, num_heads=H)
add("attention_sizes", "Attention", dict(input=att["input"], weights=normal(12, 16 + 16 + 24, scale=.4), bias=normal(56, scale=.3)), num_heads=H, qkv_hidden_sizes=[16, 16, 24]); add("attention_scale", "Attention", att, num_heads=H, scale=.2)
add("attention_bias_added", "Attention", {**att, "mask_index": None, "past": None, "attention_bias": normal(B, H, S, S)}, num_heads=H)
# do_rotary, packed keys and values: ONNX Runtime has them on graphics cards only

Q, Kx, V = normal(B, S, W), normal(B, 4, W), normal(B, 4, W); mha = dict(query=Q, key=Kx, value=V)
add("multi_head_attention", "MultiHeadAttention", mha, num_heads=H); add("multi_head_attention_bias", "MultiHeadAttention", {**mha, "bias": normal(3 * W)}, num_heads=H); add("multi_head_attention_wide_values", "MultiHeadAttention", {**mha, "value": normal(B, 4, 24)}, num_heads=H)
add("multi_head_attention_mask_ends", "MultiHeadAttention", {**mha, "bias": None, "key_padding_mask": np.array([2, 4], np.int32)}, num_heads=H); add("multi_head_attention_mask_2d", "MultiHeadAttention", {**mha, "bias": None, "key_padding_mask": np.array([[1, 1, 0, 0], [1, 1, 1, 1]], np.int32)}, num_heads=H)
add("multi_head_attention_mask_3d", "MultiHeadAttention", {**mha, "bias": None, "key_padding_mask": ints(0, 2, B, S, 4, dtype=np.int32) | np.eye(S, 4, dtype=np.int32)}, num_heads=H); add("multi_head_attention_added", "MultiHeadAttention", {**mha, "bias": None, "key_padding_mask": None, "attention_bias": normal(1, H, S, 4)}, num_heads=H)
pasts = dict(past_key=normal(B, H, 3, D), past_value=normal(B, H, 3, D)); self3 = dict(query=Q, key=normal(B, S, W), value=normal(B, S, W), bias=None, key_padding_mask=None, attention_bias=None)
add("multi_head_attention_past", "MultiHeadAttention", {**self3, **pasts}, 3, num_heads=H, unidirectional=1); add("multi_head_attention_qk", "MultiHeadAttention", {**self3, **pasts}, ["out", "present_key", "present_value", "qk"], num_heads=H, scale=.3); add("multi_head_attention_present", "MultiHeadAttention", mha, 3, num_heads=H)
# the scores handed out hold what is added to them, the mask and causality
shown = ["out", "present_key", "present_value", "qk"]; hides = np.concatenate([np.ones((B, 3), np.int32), ints(0, 2, B, S, dtype=np.int32)], 1); hides[:, 3] = 1
add("multi_head_attention_qk_mask", "MultiHeadAttention", {**self3, "key_padding_mask": hides, **pasts}, shown, num_heads=H); add("multi_head_attention_qk_causal", "MultiHeadAttention", {**self3, "attention_bias": normal(1, H, S, S + 3), **pasts}, shown, num_heads=H, unidirectional=1)
add("multi_head_attention_qk_everything", "MultiHeadAttention", {**self3, "key_padding_mask": hides, "attention_bias": normal(B, 1, S, S + 3), **pasts}, shown, num_heads=H, unidirectional=1, mask_filter_value=-500.0)
add("multi_head_attention_cross_cache", "MultiHeadAttention", dict(query=Q, key=normal(B, H, 6, D), value=normal(B, H, 6, D)), num_heads=H)

H, G, D = 4, 2, 16; W = H * D; angle = np.outer(np.arange(20), 1 / 10000 ** (np.arange(0, D, 2) / D)); cos = np.cos(angle).astype(np.float32); sin = np.sin(angle).astype(np.float32)


def gqa(name, steps=5, before=0, seq=None, outputs=3, batch=B, attention=None, positions=None, sink=None, packed=False, keep=None, **attrs):
    total = steps + before; keep = keep or before
    i = dict(query=normal(batch, steps, W), key=normal(batch, steps, G * D), value=normal(batch, steps, G * D), past_key=normal(batch, G, keep, D) , past_value=normal(batch, G, keep, D) ,
             seqlens_k=np.array(seq if seq is not None else [total - 1] * batch, np.int32), total_sequence_length=np.array(total, np.int32), cos_cache=cos if attrs.get("do_rotary") else None, sin_cache=sin if attrs.get("do_rotary") else None, position_ids=positions, attention_bias=attention, head_sink=sink)
    if packed: i["query"] = np.concatenate([i["query"], i["key"], i["value"]], 2); i["key"] = i["value"] = None
    while list(i.values())[-1] is None: i.popitem()
    def undefined(results):
        for b, last in enumerate(i["seqlens_k"]):
            for r in results[1:3]: r[b, :, last + 1:] = np.nan          # the cache behind an entry's last key
            if total == steps: results[0][b, last + 1:] = np.nan         # and the results of the padding
    add(name, "GroupQueryAttention", i, outputs, undefined=undefined if keep > total or seq is not None else None, num_heads=H, kv_num_heads=G, **attrs)


gqa("gqa_prompt"); gqa("gqa_prompt_rotary", do_rotary=1); gqa("gqa_prompt_rotary_interleaved", do_rotary=1, rotary_interleaved=1); gqa("gqa_prompt_right_padded", seq=[2, 4]); gqa("gqa_token", 1, 4); gqa("gqa_token_rotary", 1, 6, do_rotary=1); gqa("gqa_tokens_rotary", 3, 4, batch=1, do_rotary=1)
gqa("gqa_window", 9, local_window_size=3); gqa("gqa_window_token", 1, 9, local_window_size=4, do_rotary=1); gqa("gqa_softcap", softcap=5.0); gqa("gqa_softcap_bias", softcap=2.0, attention=normal(B, 1, 5, 5)); gqa("gqa_smooth_bias_window", 6, smooth_softmax=1, local_window_size=2, attention=normal(1, 1, 6, 6)); gqa("gqa_smooth", smooth_softmax=1); gqa("gqa_scale", scale=.2, do_rotary=1)
gqa("gqa_bias", attention=normal(B, 1, 5, 5)); gqa("gqa_bias_heads", attention=normal(1, H, 5, 5), do_rotary=1); gqa("gqa_positions", positions=np.array([[0, 1, 2, 3, 4], [2, 3, 4, 5, 6]]), do_rotary=1); gqa("gqa_token_positions", 1, 4, positions=np.array([[4], [7]]), do_rotary=1)
gqa("gqa_packed", packed=True, do_rotary=1); gqa("gqa_both_ways", causal=0); gqa("gqa_qk_before", outputs=["out", "present_key", "present_value", "qk"], qk_output=1); gqa("gqa_qk_after", outputs=["out", "present_key", "present_value", "qk"], qk_output=2, do_rotary=1); gqa("gqa_sink", sink=np.abs(normal(H)), smooth_softmax=0)
gqa("gqa_shared_buffer", 1, 4, keep=12, do_rotary=1); gqa("gqa_shared_buffer_batch", 1, 6, keep=12, seq=[4, 6], do_rotary=1)

# ── Gates and norms of the hybrid models ──
B, S, H = 2, 3, 4; x = normal(B, S, 16); one = lambda v, t=np.float32: np.array(v, t)
add("gated_add", "GatedAdd", dict(X=x, Y=normal(B, S, 16), gate=normal(B, S, 1)))
add("gated_rms_norm", "GatedRMSNorm", dict(X=x, scale=normal(16) + 1, gate=normal(B, S, 16)), epsilon=1e-6); add("gated_rms_norm_heads_sigmoid", "GatedRMSNorm", dict(X=x, scale=normal(4) + 1, gate=normal(B, S, 16)), epsilon=1e-5, activation="sigmoid")
add("scaled_silu", "ScaledSiLU", dict(X=x), alpha=1.7); add("scaled_silu_input", "ScaledSiLU", dict(X=x, scale=one(.6))); add("scaled_silu_default", "ScaledSiLU", dict(X=x))
add("branchwise_rms_norm", "BranchwiseRMSNorm", dict(X=normal(B, S, 3, 8)), epsilon=1e-6); add("branchwise_rms_norm_scale", "BranchwiseRMSNorm", dict(X=normal(B, S, 3, 8), scale=normal(8)), epsilon=1e-6)
add("branchwise_rms_norm_scales", "BranchwiseRMSNorm", dict(X=normal(B, S, 3, 8), scale=normal(3, 8)), epsilon=1e-4); add("branchwise_rms_norm_flat", "BranchwiseRMSNorm", dict(X=normal(B, S, 24), scale=normal(24)), num_branches=3, epsilon=1e-5)
add("linear_attention_gate", "LinearAttentionGate", dict(a=normal(B, S, H), dt_bias=normal(H), decay_scale=-np.abs(normal(H)))); add("linear_attention_gate_beta", "LinearAttentionGate", dict(a=normal(B, S, H), dt_bias=normal(H), decay_scale=-np.abs(normal(H)), b=normal(B, S, H)), 2)
engram = dict(key=normal(B, S, 3, 8), query=normal(B, S, 3, 8), value=normal(B, S, 8), key_norm_scale=normal(3, 8), query_norm_scale=normal(3, 8)); add("engram_gate", "EngramGate", engram); add("engram_gate_normed", "EngramGate", {**engram, "conv_norm_scale": normal(3, 8)}, 2, epsilon=1e-6)
add("moe_group_router", "MoEGroupRouter", dict(logits=normal(6, 16), expert_bias=normal(16, scale=.1)), top_k=3, n_group=4, topk_group=2, group_topk=2); add("moe_group_router_plain", "MoEGroupRouter", dict(logits=normal(B, 5, 12), expert_bias=normal(12, scale=.1)), top_k=4, router_sentinel=-50.0)
add("moe_group_router_scores", "MoEGroupRouter", dict(logits=normal(6, 16), expert_bias=normal(16, scale=.1)), ["", "scores", "weights"], top_k=3)
streams = normal(B, S, 3, 8); add("hyper_pre_mix", "HyperConnectionPreMix", dict(streams=streams, pre_mix=normal(B, S, 3))); add("hyper_pre_mix_one", "HyperConnectionPreMix", dict(streams=streams, pre_mix=normal(B, S, 3, 1)), reduction_scale=.5)
add("hyper_pre_mix_features", "HyperConnectionPreMix", dict(streams=streams, pre_mix=normal(B, S, 3, 8))); add("hyper_pre_mix_flat", "HyperConnectionPreMix", dict(streams=streams.reshape(B, S, 24), pre_mix=normal(B, S, 24)), num_branches=3)
add("hyper_post_mix", "HyperConnectionPostMix", dict(streams=streams, block_output=normal(B, S, 8), post_mix=normal(B, S, 3))); add("hyper_post_mix_streams", "HyperConnectionPostMix", dict(streams=streams, block_output=normal(B, S, 8), post_mix=normal(B, S, 3, 1), stream_mix=normal(B, S, 3, 3)))
add("hyper_post_mix_flat", "HyperConnectionPostMix", dict(streams=streams.reshape(B, S, 24), block_output=normal(B, S, 8), post_mix=normal(B, S, 3, 8), stream_mix=normal(B, S, 3, 3)), num_branches=3)

# ── Positions of three axes ──
angle = np.outer(np.arange(16), 1 / 10000 ** (np.arange(0, 12, 2) / 12)); cos = np.cos(angle).astype(np.float32); sin = np.sin(angle).astype(np.float32); at3 = ints(0, 16, 3, B, 5)
for layout, name in ((0, "sections"), (1, "woven")):
    add(f"mrotary_{name}", "MRotaryEmbedding", dict(input=normal(B, 2, 5, 12), position_ids=at3, cos_cache=cos, sin_cache=sin), mrope_section=[2, 2, 2], mrope_layout=layout); add(f"mrotary_{name}_uneven", "MRotaryEmbedding", dict(input=normal(B, 2, 5, 12), position_ids=at3, cos_cache=cos, sin_cache=sin), mrope_section=[4, 1, 1], mrope_layout=layout, interleaved=1)
    add(f"mrotary_{name}_3d_partial", "MRotaryEmbedding", dict(input=normal(B, 5, 40), position_ids=at3, cos_cache=cos, sin_cache=sin), mrope_section=[2, 2, 2], mrope_layout=layout, num_heads=2, rotary_embedding_dim=12, scale=.5)

# ── Tensors ──
add("cdist", "CDist", dict(A=normal(5, 7), B=normal(4, 7)), metric="euclidean"); add("cdist_squared", "CDist", dict(A=normal(5, 7), B=normal(4, 7)), metric="sqeuclidean"); add("cdist_default", "CDist", dict(A=normal(3, 2), B=normal(6, 2)))
picture = normal(2, 3, 7, 9); boxes = np.array([[0, 0, 1, 1], [.1, .2, .8, .6], [.9, .7, .2, .1], [-.3, .4, .5, 1.4]], np.float32); which = np.array([0, 1, 1, 0], np.int32)
for mode in ("bilinear", "nearest"): add(f"crop_and_resize_{mode}", "CropAndResize", dict(X=picture, rois=boxes, batch_indices=which, crop_size=np.array([4, 5], np.int32)), const=("crop_size",), mode=mode, extrapolation_value=3.5)
add("crop_and_resize_one", "CropAndResize", dict(X=picture, rois=boxes, batch_indices=which, crop_size=np.array([1, 1], np.int32)), const=("crop_size",)); add("crop_and_resize_size_given", "CropAndResize", dict(X=picture, rois=boxes, batch_indices=which, crop_size=np.array([3, 2], np.int32)))
add("expand_dims", "ExpandDims", dict(X=normal(2, 3), axis=one(1, np.int32)), const=("axis",)); add("expand_dims_negative", "ExpandDims", dict(X=normal(2, 3), axis=one(-1, np.int32)), const=("axis",))
add("inverse", "Inverse", dict(X=normal(4, 4) + 2 * np.eye(4, dtype=np.float32)), atol=1e-4); add("inverse_batch", "Inverse", dict(X=normal(2, 3, 5, 5)[:, :, ::-1] + 3 * np.eye(5, dtype=np.float32)[::-1]), atol=1e-4)
add("unfold", "UnfoldTensor", dict(input=normal(3, 11, 2)), dim=1, size=4, step=3); add("unfold_last", "UnfoldTensor", dict(input=normal(3, 11)), size=5); add("unfold_first", "UnfoldTensor", dict(input=normal(6, 2, 3)), dim=-3, size=2, step=2)
said = np.array([[1, 2, 3, 1, 2, 4, 1, 2], [5, 6, 5, 6, 5, 6, 7, 5]]); add("ngram_repeat_block", "NGramRepeatBlock", dict(input_ids=said, scores=normal(2, 10)), ngram_size=3); add("ngram_repeat_block_2", "NGramRepeatBlock", dict(input_ids=said, scores=normal(2, 10)), ngram_size=2)
add("ngram_repeat_block_1", "NGramRepeatBlock", dict(input_ids=said, scores=normal(2, 10)), ngram_size=1); add("ngram_repeat_block_short", "NGramRepeatBlock", dict(input_ids=said[:, :2], scores=normal(2, 10)), ngram_size=5)
source = np.array([3, 4, 5, 6, 7, 3, 4, 8, 9]); add("bifurcation_first", "BifurcationDetector", dict(src_tokens=source, cur_tokens=np.array([1, 4]), prev_suffix_match_idx=one(0, np.int64)), 2, min_ngram_size=1, max_ngram_size=3)
add("bifurcation", "BifurcationDetector", dict(src_tokens=source, cur_tokens=np.array([1, 3, 4]), prev_suffix_match_idx=one(2, np.int64), pred_tokens=np.array([5, 6, 7, 9, 1, 2, 3, 4])), 2, min_ngram_size=1, max_ngram_size=3)
add("bifurcation_all", "BifurcationDetector", dict(src_tokens=source, cur_tokens=np.array([1]), prev_suffix_match_idx=one(6, np.int64), pred_tokens=np.array([4, 8, 9, 5])), 2, min_ngram_size=1, max_ngram_size=2)
add("dynamic_time_warping", "DynamicTimeWarping", dict(input=normal(6, 9))); add("dynamic_time_warping_3d", "DynamicTimeWarping", dict(input=np.abs(normal(1, 12, 5))))
add("sample_op", "SampleOp", dict(X=normal(2, 3)))
# a mask of one plane: with more, ONNX Runtime 1.32 takes the plane from (plane x size) % planes, which is no plane of the mask
for d, k, p, st in ((1, [3], [1, 1], [2]), (2, [2, 3], [0, 1, 1, 0], [1, 2]), (3, [2, 2, 2], [0] * 6, [1, 2, 1])):
    size = (2, 3, *(9, 8, 5)[:d]); add(f"maxpool_with_mask_{d}d", "MaxpoolWithMask", dict(X=normal(*size), M=ints(0, 4, 1, 1, *size[2:], dtype=np.int32).clip(0, 1)), kernel_shape=k, pads=p, strides=st)
add("nhwc_maxpool", "NhwcMaxPool", dict(x=ints(-128, 128, 2, 7, 6, 3, dtype=np.int8)), kernel_shape=[3, 2], strides=[2, 1], pads=[1, 0, 1, 1]); add("nhwc_maxpool_u8", "NhwcMaxPool", dict(x=ints(0, 256, 1, 8, 8, 2, dtype=np.uint8)), kernel_shape=[2, 2], strides=[2, 2])
wide = dict(X=normal(1, 2, 5, 6), W=normal(2, 3, 3, 3), Pads=np.array([1, 0, 1, 1]), B=normal(3)); add("conv_transpose_dynamic_pads", "ConvTransposeWithDynamicPads", wide, strides=[2, 2], kernel_shape=[3, 3]); add("conv_transpose_dynamic_pads_constant", "ConvTransposeWithDynamicPads", wide, const=("W", "Pads", "B"), strides=[2, 1], output_padding=[1, 0], kernel_shape=[3, 3])
letters = np.array([[3, 1, 4, 1, 5, 0, 0], [2, 7, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0], [6, 2, 6, 4, 3, 3, 1]], np.int32); add("word_conv_embedding", "WordConvEmbedding", dict(Sequence=letters, W=normal(5, 1, 3, 4), B=normal(5), C=normal(8, 4)), const=("W", "B", "C"))

# ── Quantized ──
qx = ints(0, 256, 2, 5, 12, dtype=np.uint8); zero = lambda v, t: one(v, t); W = 16
quant = dict(input=qx, weight=ints(-128, 128, 12, 3 * W, dtype=np.int8), bias=normal(3 * W, scale=.3), input_scale=one(.02), weight_scale=one(.004), mask_index=None, input_zero_point=one(131, np.uint8), weight_zero_point=one(0, np.int8))
add("qattention", "QAttention", quant, num_heads=2); add("qattention_mask", "QAttention", {**quant, "mask_index": np.array([3, 5], np.int32)}, num_heads=2); add("qattention_unidirectional", "QAttention", quant, num_heads=2, unidirectional=1)
add("qattention_columns", "QAttention", {**quant, "weight_scale": np.abs(normal(3 * W, scale=.004)) + .001, "weight_zero_point": np.zeros(3 * W, np.int8)}, const=("weight", "bias", "weight_scale", "weight_zero_point"), num_heads=2)
add("qattention_uint8_past", "QAttention", {**quant, "weight": ints(0, 256, 12, 3 * W, dtype=np.uint8), "weight_zero_point": one(127, np.uint8), "past": normal(2, 2, 2, 3, 8)}, 2, num_heads=2, unidirectional=1)
gemm = dict(A=ints(0, 256, 3, 4, dtype=np.uint8), a_scale=one(.02), a_zero_point=one(120, np.uint8), B=ints(-128, 128, 4, 5, dtype=np.int8), b_scale=one(.03), b_zero_point=one(3, np.int8), C=ints(-2000, 2000, 5, dtype=np.int32))
add("qgemm_float", "QGemm", gemm, alpha=.7); add("qgemm", "QGemm", {**gemm, "y_scale": one(.4), "y_zero_point": one(100, np.uint8)}, alpha=1.0)
add("qgemm_turned_columns", "QGemm", {**gemm, "A": gemm["A"].T.copy(), "B": gemm["B"].T.copy(), "b_scale": np.abs(normal(5, scale=.02)) + .01, "b_zero_point": ints(-9, 9, 5, dtype=np.int8), "C": ints(-900, 900, 3, 5, dtype=np.int32), "y_scale": one(.3), "y_zero_point": one(90, np.uint8)}, transA=1, transB=1)
add("qgemm_no_c", "QGemm", {**gemm, "C": None, "y_scale": one(.5), "y_zero_point": one(128, np.uint8)}); add("matmul_integer_16", "MatMulInteger16", dict(A=ints(-900, 900, 2, 3, 4, dtype=np.int16), B=ints(-900, 900, 2, 4, 5, dtype=np.int16)))
q8 = lambda *shape: ints(0, 256, *shape, dtype=np.uint8); qe = dict(input_ids=ints(0, 20, 2, 5, dtype=np.int32), segment_ids=ints(0, 2, 2, 5, dtype=np.int32), word_embedding_quant=q8(20, 8), position_embedding_quant=q8(9, 8), segment_embedding=q8(2, 8), gamma_quant=q8(8), beta_quant=q8(8), mask=np.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], np.int32))
for n, (sc, z) in dict(word=(.01, 120), position=(.012, 130), segment=(.02, 110), gamma=(.008, 3), beta=(.005, 128)).items(): qe[n + "_scale"] = one(sc)
for n, (sc, z) in dict(word=(.01, 120), position=(.012, 130), segment=(.02, 110), gamma=(.008, 3), beta=(.005, 128)).items(): qe[n + "_zero_point"] = one(z, np.uint8)
add("qembed_layer_norm", "QEmbedLayerNormalization", qe, 2, epsilon=1e-5)
for kind in (0, 1): add(f"matmul_bnb4_{('fp4', 'nf4')[kind]}", "MatMulBnb4", dict(A=normal(2, 3, 34), B=ints(0, 256, 34 * 5 // 2, dtype=np.uint8), absmax=np.abs(normal((34 * 5 + 15) // 16))), const=("B", "absmax"), K=34, N=5, block_size=16, quant_type=kind)
# transB=0: ONNX Runtime 1.32 turns the weights nevertheless and reads behind their end. The right product, from the weights as it decodes them (the rows of an identity times them)
weights = dict(B=ints(0, 256, 34 * 5 // 2, dtype=np.uint8), absmax=np.abs(normal((34 * 5 + 31) // 32))); decoded = add("matmul_bnb4_decoded", "MatMulBnb4", dict(A=np.eye(34, dtype=np.float32), **weights), const=("B", "absmax"), K=34, N=5, block_size=32, quant_type=1)[0]
a = normal(3, 5); add("matmul_bnb4_backward", "MatMulBnb4", dict(A=a, **weights), const=("B", "absmax"), instead=[a @ decoded.T], K=34, N=5, block_size=32, quant_type=1, transB=0)
# ONNX Runtime quantizes the activations of this LSTM as well: its results are those of the LSTM with these weights only to about 1 part in 100
for name, t, many, more in (("", np.int8, False, {}), ("_uint8_columns_both_ways", np.uint8, True, dict(direction="bidirectional"))):
    dirs = 2 if more else 1; low, high = (-90, 90) if t == np.int8 else (30, 210); size = (dirs, 24) if many else (dirs,); z = 0 if t == np.int8 else 120
    lstm = dict(X=normal(4, 2, 5), W=ints(low, high, dirs, 5, 24, dtype=t), R=ints(low, high, dirs, 6, 24, dtype=t), B=normal(dirs, 48, scale=.2), sequence_lens=None, initial_h=normal(dirs, 2, 6, scale=.3), initial_c=normal(dirs, 2, 6, scale=.3), P=None,
                W_scale=np.abs(normal(*size, scale=.002)) + .005, W_zero_point=np.full(size, z, t), R_scale=np.abs(normal(*size, scale=.002)) + .005, R_zero_point=np.full(size, z, t))
    add("dynamic_quantize_lstm" + name, "DynamicQuantizeLSTM", lstm, 3, const=("W", "R", "B", "W_scale", "W_zero_point", "R_scale", "R_zero_point"), hidden_size=6, rtol=2e-2, atol=2e-2, **more)

# ── Recurrent operators ──
# What ONNX Runtime 1.32 does not have yet (trees of guessed tokens, transitions handed back, windows of states, filters that share a state), written out here after its documentation, one token at a time;
# checked below against ONNX Runtime wherever it has the case
def check_near(results, mine, name, part):      # ONNX Runtime rounds the activations to 8 bits in some of these
    global compared; compared += 1
    if np.abs(results[0].astype(np.float32) - mine[0].astype(np.float32)).max() > part * np.abs(mine[0]).max(): refused.append(f"{name}: the loops here give {np.abs(results[0] - mine[0]).max():.3g} of {np.abs(mine[0]).max():.3g} other values than ONNX Runtime")
def check(results, mine, name):
    for i, (a, b) in enumerate(zip(results, mine)):
        if a.shape != b.shape or not np.allclose(a, b, rtol=2e-3, atol=2e-5): refused.append(f"{name}: output {i} of the loops here is not ONNX Runtime's")
    global compared; compared += 1

def chain(parents, first, t):       # the tokens before t, newest first
    if parents is None or parents[first] == -2: return list(range(t - 1, -1, -1))
    out = []; p = parents[first + t]
    while p >= 0: out.append(int(p)); p = parents[first + p]
    return out

def delta_net(i, a, wanted):
    q, k, v = i["query"], i["key"], i["value"]; s0 = i["initial_state"]; lead = q.shape[:-1] if k is None else q.shape[:-2]; n = int(np.prod(lead)); per_key = i["decay"] is not None and i["decay"].ndim == len(lead) + 2
    if k is None: h, dv, dk = s0.shape[1:]; kh = (q.shape[-1] - h * dv) // (2 * dk); q, k, v = np.split(q.reshape(n, -1), [kh * dk, 2 * kh * dk], 1)
    else: kh, dk = q.shape[-2:]; h, dv = v.shape[-2:]
    q, k, v = q.reshape(n, kh, dk).astype(np.float64), k.reshape(n, kh, dk).astype(np.float64), v.reshape(n, h, dv).astype(np.float64); cu = i["cu_seqlens"]; b = len(cu) - 1 if cu is not None else lead[0] if len(lead) == 2 else s0.shape[0]
    if cu is None: cu = np.arange(b + 1) * (n // b)
    if a.get("qk_l2_norm"): e = 1e-6 if a["gate_activation"] in ("sigmoid", "kda") else 1e-12; q, k = (x / np.sqrt((x * x).sum(-1, keepdims=True) + e) for x in (q, k))
    wide = dk if per_key else 1; g = np.ones((n, h, wide)); rates = np.ones((n, h))
    if i["decay"] is not None:
        x = i["decay"].reshape(n, h, wide).astype(np.float64)
        if a["gate_activation"] != "none":
            x = x + i["dt_bias"].reshape(h, -1); f = np.exp(i["a_log"].astype(np.float64))[:, None]; x = -f * np.logaddexp(0, x) if a["gate_activation"] in ("softplus", "qwen") else a.get("gate_lower_bound", -5.0) / (1 + np.exp(-f * x))
        g = np.exp(x)
    if i["beta"] is not None: rates = i["beta"].reshape(n, h).astype(np.float64); rates = 1 / (1 + np.exp(-rates)) if a["beta_activation"] == "sigmoid" else rates
    reads = i["beta"] is not None; c = a["state_update_capacity"]; key_of = np.repeat(k, h // kh, 1); query_of = np.repeat(q, h // kh, 1); scale = a.get("scale", 0.0) or 1 / np.sqrt(dk); parents = i["tree_parent_ids"]
    out = np.zeros((n, h, dv)); final = np.zeros((b, h, dv, dk)) if s0 is None else s0.astype(np.float64).copy(); record = np.zeros((b, c * (h * wide + kh * dk + h * dv))); parts = [c * h * wide, c * (h * wide + kh * dk)]
    active = c > 0 and (i["state_update_active"] is None or i["state_update_active"][0] != 0)
    for e in range(b):
        s = final[e]; first, length = int(cu[e]), int(cu[e + 1] - cu[e])
        if i["pending_count"] is not None:
            pd, pk, pv = (x.reshape(c, *y) for x, y in zip(np.split(i["pending_state_update"][e].astype(np.float64), parts), ((h, wide), (kh, dk), (h, dv))))
            for t in range(max(0, min(int(i["pending_count"][e]), c))): s = s * pd[t][:, None, :] + pv[t][:, :, None] * np.repeat(pk[t], h // kh, 0)[:, None, :]
        begin = s; kept = {}; asked = max(0, min(int(i["capture_count"][e]), c)) if active else 0; rd, rk, rv = np.zeros((c, h, wide)), np.zeros((c, kh, dk)), np.zeros((c, h, dv))
        for t in range(length):
            before = chain(parents, first, t); s = kept[before[0]] if before else begin; w = first + t; s = s * g[w][:, None, :]
            u = rates[w][:, None] * (v[w] - ((s * key_of[w][:, None, :]).sum(-1) if reads else 0)); s = s + u[:, :, None] * key_of[w][:, None, :]; out[w] = scale * (s * query_of[w][:, None, :]).sum(-1); kept[t] = s
            if t < asked: rd[t], rk[t], rv[t] = g[w], k[w], u
        record[e] = np.concatenate([rd.ravel(), rk.ravel(), rv.ravel()]); final[e] = begin if i["pending_count"] is not None and wanted > 2 and length > 0 and asked == length else s
    return [x.astype(np.float32) for x in (out.reshape(*lead, h, dv), final, record)][:wanted]

def packed_filter(i, a, wanted):
    x, w, cu, s0 = i["input"].astype(np.float64), i["weight"].astype(np.float64), i["cumulative_sequence_length"], i["initial_state"].astype(np.float64); n, c = x.shape; b = len(cu) - 1; taps = w.shape[2]; dil = a["dilation"]; pad = (taps - 1) * dil; cap = a["state_update_capacity"]
    every = a.get("total_state_channels", 0) or c; at = a.get("state_slice_offset", 0); mine = s0[:, at:at + c] if s0.shape[1] == every else s0; final = np.zeros((b, every, pad)); seen = np.zeros((b, cap, every)); out = np.zeros((n, c)); parents = i["tree_parent_ids"]
    if at: final[:, :at] = i["base_final_state"][:, :at] if i["base_final_state"] is not None else 0; seen[:, :, :at] = i["base_state_update"][:, :, :at] if i["base_state_update"] is not None else 0
    for e in range(b):
        first, length = int(cu[e]), int(cu[e + 1] - cu[e]); old = mine[e]
        if i["pending_count"] is not None: p = max(0, min(int(i["pending_count"][e]), cap)); old = np.concatenate([old, i["pending_state_update"][e][:p, at if s0.shape[1] == every else 0:][:, :c].T], 1)[:, p:]
        def behind(t): return np.concatenate([old, *[x[first + r][:, None] for r in reversed(chain(parents, first, t))], x[first + t][:, None]], 1)       # the history of a token and itself
        for t in range(length):
            line = behind(t)[:, ::-1][:, ::dil][:, :taps][:, ::-1]; weights = w[:, 0, :]
            if i["kernel_delta"] is not None:
                d = i["kernel_delta"][first + t]; d = d if a.get("delta_layout", "tap_major") == "tap_major" else d.T; d = np.repeat(d, a["group_size"], 1); o = a.get("delta_offset", 0); weights = (weights + np.stack([d[o + 1], d[o]], 1)) * np.array([[float(i["previous_mask"][first + t, 0]), 1.0]])
            y = (line * weights).sum(1) + (i["bias"] if i["bias"] is not None else 0); y = (y + (x[first + t] if a.get("skip_connection") else 0)) * a.get("output_scale", 1.0); y = y / (1 + np.exp(-y)) if a.get("activation", "none") != "none" else y; out[first + t] = y + (i["residual"][first + t] if i["residual"] is not None else 0)
        asked = max(0, min(int(i["capture_count"][e]), cap)) if i["capture_count"] is not None else 0; m = min(asked, length); seen[e, :m, at:at + c] = x[first:first + m]
        final[e, at:at + c] = old if i["pending_count"] is not None and wanted > 2 and length > 0 and asked == length or length == 0 else behind(length - 1)[:, -pad:] if pad else final[e, at:at + c]
    return [r.astype(np.float32) for r in (out, final, seen)][:wanted]

def unit(x): return (x / np.sqrt((x * x).sum(-1, keepdims=True))).astype(np.float32)
def fade(*shape): return -np.abs(normal(*shape, scale=.5)) - np.float32(.01)
def rate(*shape): return rng.uniform(.05, .95, shape).astype(np.float32)
rules = {"linear": (0, 0), "gated": (1, 0), "delta": (0, 1), "gated_delta": (1, 1)}
def linear_attention(name, rule, qh, h, kh=None, b=2, t=7, dk=4, dv=6, per_key=False, shared=False, past=True, **more):
    kh = kh or h; decays, rates = rules[rule]
    add(f"linear_attention_{name}", "LinearAttention", dict(query=normal(b, t, qh * dk), key=unit(normal(b, t, kh, dk)).reshape(b, t, kh * dk), value=normal(b, t, h * dv), past_state=normal(b, h, dk, dv, scale=.3) if past else None,
        decay=fade(b, t, h * (dk if per_key else 1)) if decays else None, beta=rate(b, t, 1 if shared else h) if rates else None), 2, q_num_heads=qh, kv_num_heads=h, update_rule=rule, **more)
for r in rules: linear_attention(r, r, 3, 3)
linear_attention("per_key", "gated_delta", 3, 3, per_key=True, shared=True, scale=.7); linear_attention("gated_per_key_no_past", "gated", 2, 2, per_key=True, past=False); linear_attention("many_queries", "gated_delta", 6, 2); linear_attention("many_values", "gated_delta", 2, 6)
linear_attention("shared_keys", "gated_delta", 6, 6, kh=2); linear_attention("many_values_shared_keys", "delta", 3, 6, kh=3); linear_attention("one_token", "gated_delta", 2, 4, t=1); linear_attention("long", "gated_delta", 2, 2, b=1, t=130, dk=8, dv=5)

def gated_delta_net(name, lengths=None, b=2, t=5, rule="gated_delta", kh=2, h=4, dk=6, dv=5, per_key=False, packed=False, rank4=False, state=True, gate="none", rates="none", capture=None, capacity=0, active=None, pending=None, parents=None, bias_per_key=False, outputs=3, **more):
    b = len(lengths) if lengths else b; n = sum(lengths) if lengths else b * t; lead = (b, t) if rank4 else (n,); decays, has_rate = rules[rule]; soft = gate != "none"
    q, k, v = normal(*lead, kh, dk), normal(*lead, kh, dk), normal(*lead, h, dv)
    if not more.get("qk_l2_norm"): k = unit(k)
    if packed: q, k, v = np.concatenate([x.reshape(*lead, -1) for x in (q, k, v)], -1), None, None
    row = capacity * (h * (dk if per_key else 1) + kh * dk + h * dv); record = None
    if pending is not None:
        c = capacity; record = np.concatenate([np.exp(fade(b, c * h * (dk if per_key else 1))), unit(normal(b, c, kh, dk)).reshape(b, -1), normal(b, c * h * dv, scale=.4)], 1); assert record.shape == (b, row)
    i32 = lambda x: None if x is None else np.array(x, np.int32)
    inputs = dict(query=q, key=k, value=v, cu_seqlens=i32(np.cumsum([0] + lengths)) if lengths else None, decay=(normal(*lead, h, *([dk] if per_key else [])) if soft else fade(*lead, h, *([dk] if per_key else []))) if decays else None,
        beta=(normal(*lead, h) if rates == "sigmoid" else rate(*lead, h)) if has_rate else None, initial_state=normal(b, h, dv, dk, scale=.3) if state else None, a_log=normal(h, scale=.3) if soft else None, dt_bias=normal(h * (dk if bias_per_key else 1), scale=.3) if soft else None,
        capture_count=i32(capture), state_update_active=i32(active), pending_state_update=record, pending_count=i32(pending), tree_parent_ids=i32(parents))
    attributes = dict(update_rule=rule, gate_activation=gate, beta_activation=rates, state_update_capacity=capacity, **more); mine = delta_net(inputs, attributes, outputs); new = pending is not None or parents is not None
    results = add(f"gated_delta_net_{name}", "GatedDeltaNet", inputs, outputs, instead=mine if new else None, **attributes)
    if not new and results: check(results, mine, name)
for r in rules: gated_delta_net(r, rule=r, outputs=2)
gated_delta_net("packed", packed=True, outputs=2); gated_delta_net("rank4_no_state", rank4=True, state=False, outputs=2); gated_delta_net("ragged", lengths=[3, 0, 6, 1], outputs=2); gated_delta_net("ragged_no_state", lengths=[4, 2], state=False, rule="gated", outputs=1)
gated_delta_net("softplus", gate="softplus", rates="sigmoid", qk_l2_norm=1, packed=True, outputs=2); gated_delta_net("kda", gate="kda", rates="sigmoid", qk_l2_norm=1, per_key=True, gate_lower_bound=-3.0, outputs=2, scale=1.0); gated_delta_net("qwen_bias_per_key", gate="qwen", per_key=True, bias_per_key=True, outputs=2)
gated_delta_net("capture", lengths=[3, 6], capture=[2, 9], capacity=4); gated_delta_net("capture_per_key", per_key=True, capture=[0, 5], capacity=5, gate="softplus", qk_l2_norm=1); gated_delta_net("capture_linear", rule="linear", capture=[3, 1], capacity=3); gated_delta_net("capture_off", capture=[2, 2], capacity=3, active=[0]); gated_delta_net("capture_on", capture=[2, 2], capacity=3, active=[1])
gated_delta_net("pending", lengths=[3, 0, 5], capture=[3, 2, 1], capacity=4, pending=[2, 3, 0]); gated_delta_net("pending_per_key", per_key=True, capture=[5, 2], capacity=5, pending=[9, 1]); gated_delta_net("pending_no_record", capture=[5, 5], capacity=5, pending=[1, 2], outputs=2)
gated_delta_net("tree", lengths=[6, 4, 3], parents=[-1, 0, 0, 1, 1, 3, -2, -2, -2, -2, -1, -1, 1], outputs=2); gated_delta_net("tree_capture", t=5, parents=[-1, 0, 1, 0, 3, -1, 0, 0, 0, 2], capture=[5, 2], capacity=5, pending=[1, 0], rates="sigmoid"); gated_delta_net("one_token", t=1, b=3, outputs=2, chunk_size=1)

def causal(name, x, w, bias=True, past=None, **more): add(f"causal_conv_{name}", "CausalConvWithState", dict(input=x, weight=w, bias=normal(w.shape[0]) if bias else None, past_state=past), 2, **more)
causal("first", normal(2, 5, 9), normal(5, 1, 4), past=normal(2, 5, 3)); causal("first_silu_no_past", normal(2, 5, 9), normal(5, 1, 4), bias=False, activation="silu"); causal("first_short", normal(2, 3, 2), normal(3, 1, 3), past=normal(2, 3, 6), dilation=3); causal("first_one", normal(3, 4, 1), normal(4, 1, 4), past=normal(3, 4, 3), activation="swish")
causal("last", normal(2, 9, 5), normal(5, 1, 4), past=normal(2, 3, 5), channels_last=1); causal("last_axes_dilated", normal(2, 7, 2, 3), normal(6, 1, 3), past=normal(2, 4, 2, 3), channels_last=1, dilation=2, activation="silu"); causal("last_no_past", normal(1, 2, 4), normal(4, 1, 5), bias=False, channels_last=1); causal("one_tap", normal(2, 3, 5), normal(3, 1, 1))

def varlen(name, lengths, c=4, k=3, dilation=1, bias=True, capture=None, capacity=0, pending=None, parents=None, outputs=3, delta=None, mask=None, residual=False, shared=0, others=False, new=False, **more):
    b = len(lengths); i32 = lambda x: None if x is None else np.array(x, np.int32)
    n = sum(lengths); pad = (k - 1) * dilation; every = shared or c
    inputs = dict(input=normal(n, c), weight=normal(c, 1, k), cumulative_sequence_length=i32(np.cumsum([0] + lengths)), bias=normal(c) if bias else None, initial_state=normal(b, every, pad), capture_count=i32(capture), kernel_delta=normal(n, *delta, scale=.3) if delta else None, previous_mask=np.array(mask, np.float32)[:, None] if mask else None,
        residual=normal(n, c) if residual else None, base_final_state=normal(b, every, pad) if others else None, base_state_update=normal(b, capacity, every) if others and capacity else None, pending_state_update=normal(b, capacity, every) if pending else None, pending_count=i32(pending), tree_parent_ids=i32(parents))
    attributes = dict(dilation=dilation, state_update_capacity=capacity, **more); attributes.update(dict(total_state_channels=shared) if shared else {}); mine = packed_filter(inputs, attributes, outputs); new = new or bool(pending or parents or delta or residual or shared)
    results = add(f"varlen_causal_conv_{name}", "VarlenCausalConvWithState", inputs, outputs, instead=mine if new else None, **attributes)
    if not new and results: check(results, mine, name)
varlen("plain", [4, 1, 7], outputs=2); varlen("silu_dilated", [5, 2], dilation=3, activation="silu", bias=False, outputs=2); varlen("empty_text", [3, 0, 4], outputs=2); varlen("capture", [4, 2, 6], capture=[2, 5, 0], capacity=3); varlen("pending", [4, 2, 6], capture=[4, 1, 6], capacity=4, pending=[1, 3, 0])
varlen("pending_more_than_history", [2, 3], capture=[1, 3], capacity=5, pending=[5, 4]); varlen("pending_no_record", [2, 3], capture=[2, 3], capacity=4, pending=[2, 1], outputs=2); varlen("tree", [6, 3, 4], k=4, parents=[-1, 0, 0, 1, 1, 3, -2, -2, -2, -1, -1, 1, 0], outputs=2); varlen("tree_pending", [5, 3], k=4, parents=[-1, 0, 1, 0, 3, -1, 0, 0], capture=[5, 2], capacity=5, pending=[2, 1], activation="silu")
varlen("one_token", [1, 1], k=4, outputs=2)
varlen("skip_scale_residual", [4, 3], activation="silu", skip_connection=1, output_scale=.5, residual=True, outputs=2, new=True); varlen("shared_state", [4, 2], c=3, shared=8, state_slice_offset=4, others=True, capture=[3, 1], capacity=3); varlen("shared_state_first", [2, 5], c=3, shared=5, outputs=2, dilation=2)
varlen("shared_state_pending", [2, 3], c=2, shared=4, state_slice_offset=1, others=True, capture=[2, 2], capacity=3, pending=[1, 3])
varlen("two_taps", [3, 1, 4], c=6, k=2, bias=False, delta=(3, 2), mask=[1, 0, .5, 1, 0, 1, 1, .25], group_size=3, delta_offset=1, outputs=2); varlen("two_taps_group_major", [3, 2], c=4, k=2, bias=False, delta=(2, 2), mask=[1, 1, 0, 1, 1], group_size=2, delta_layout="group_major", capture=[2, 2], capacity=2)

# windows of states: ONNX Runtime has them on CUDA only. The state after each of the last tokens is that of a call that ends there
def last_states(name, op, inputs, axis, slots, state, **more):
    n = next(iter(inputs.values())).shape[axis]; window = np.zeros((slots, *state.shape), np.float32); past = {"past_state": state}
    for j in range(slots):
        m = n - slots + j + 1
        if m <= 0: continue
        cut = {k: (v if v is None or k in ("weight", "bias") else np.take(v, range(m), axis)) for k, v in inputs.items()}; r = run_only(op, {**cut, **past}, 2, **more); window[j] = r[1]
    junk = np.concatenate([normal(slots - 1, *state.shape), state[None]]); order = {k: ({**inputs, "past_state": junk})[k] for k in more_inputs[op]}
    add(name, op, order, 2, instead=[r[0], window], state_window=slots, **more)
more_inputs = dict(LinearAttention=("query", "key", "value", "past_state", "decay", "beta"), CausalConvWithState=("input", "weight", "bias", "past_state"))
def run_only(op, inputs, outputs, **attrs):
    ordered = {k: inputs[k] for k in more_inputs[op]}; names = [f"out{i}" for i in range(outputs)]
    model = h.make_model(h.make_graph([h.make_node(op, list(ordered), names, domain=MS, **attrs)], op, [h.make_tensor_value_info(k, h.np_dtype_to_tensor_dtype(v.dtype), v.shape) for k, v in ordered.items()], [h.make_empty_tensor_value_info(n) for n in names]), opset_imports=[h.make_opsetid("", 21), h.make_opsetid(MS, 1)], ir_version=10)
    return ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, ordered)
for t, slots in ((6, 3), (2, 4), (1, 1)): last_states(f"linear_attention_window_{slots}_of_{t}", "LinearAttention", dict(query=normal(2, t, 8), key=unit(normal(2, t, 2, 4)).reshape(2, t, 8), value=normal(2, t, 10), decay=fade(2, t, 2), beta=rate(2, t, 2)), 1, slots, normal(2, 2, 4, 5, scale=.3), q_num_heads=2, kv_num_heads=2)
last_states("causal_conv_window", "CausalConvWithState", dict(input=normal(2, 3, 5), weight=normal(3, 1, 4), bias=normal(3)), 2, 3, normal(2, 3, 3)); last_states("causal_conv_window_last_short", "CausalConvWithState", dict(input=normal(2, 2, 3), weight=normal(3, 1, 4), bias=normal(3)), 1, 4, normal(2, 3, 3), channels_last=1)
# a slice of the channels, a longer history than the filter reaches back, its own layout, and a record of the first tokens
x, w, b, past = normal(2, 5, 7), normal(3, 1, 3), normal(3), normal(2, 3, 4); part = x[:, :, 2:5]; made = run_only("CausalConvWithState", dict(input=part, weight=w, bias=b, past_state=past[:, :, -2:].transpose(0, 2, 1)), 2, channels_last=1)[0]; line = np.concatenate([past, part.transpose(0, 2, 1)], 2)
for order in (0, 1): turn = (0, 2, 1) if order else (0, 1, 2); add(f"causal_conv_slice_{order}", "CausalConvWithState", dict(input=x, weight=w, bias=b, past_state=past.transpose(turn)), 3, instead=[made, line[:, :, -4:].transpose(turn), np.concatenate([part, np.zeros((2, 3, 3), np.float32)], 1)], channels_last=1, input_channel_offset=2, input_channels=3, state_length=4, state_channels_last=order, state_update_capacity=8)
i = dict(input=x[:, :, :3].reshape(10, 3), weight=w, cumulative_sequence_length=np.array([0, 5, 10]), bias=b, initial_state=past[:, :, :2], capture_count=None, kernel_delta=None, previous_mask=None, residual=None, base_final_state=None, base_state_update=None, pending_state_update=None, pending_count=None, tree_parent_ids=np.array([-1, 0, 0, 1, 3, -2, -2, -2, -2, -2]))
tree, last, _ = packed_filter(i, dict(dilation=1, state_update_capacity=0), 3); rows = np.concatenate([past[:, :, :2], x[:, :, :3].transpose(0, 2, 1)], 2)[:, :, -2:]      # the state keeps the order of the rows here, whatever the tree
add("causal_conv_tree", "CausalConvWithState", dict(input=x[:, :, :3], weight=w, bias=b, past_state=past[:, :, :2].transpose(0, 2, 1), tree_parent_ids=i["tree_parent_ids"].astype(np.int32)), 2, instead=[tree.reshape(2, 5, 3), rows.transpose(0, 2, 1)], channels_last=1, input_channels=3)

# ── Mixtures of experts ──
# The rules of the documentation in numpy, with whole weights; checked against ONNX Runtime wherever its CPU version has the form
def experts(x, router, w1, b1, w2, b2, w3=None, b3=None, k=1, activation_type="relu", swiglu_fusion=0, activation_alpha=1.0, activation_beta=0.0, swiglu_limit=np.inf, swiglu_limit_after_activation=0, normalize_routing_weights=0, routing_type="softmax", routed_scaling_factor=1.0, router_weights=None, **_):
    rows = x.reshape(-1, x.shape[-1]).astype(np.float64); r = router.astype(np.float64); n, e = r.shape; out = np.zeros_like(rows); sigmoid = routing_type == "sigmoid"; own = router_weights
    if sigmoid: p = 1 / (1 + np.exp(-r)); order = np.argsort(-(p + (own if own is not None and own.ndim == 1 else 0)), 1, kind="stable")
    else: p = np.exp(r - r.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); order = e - 1 - np.argsort(-r[:, ::-1], 1, kind="stable")
    if own is not None and own.ndim == 2: p = own.astype(np.float64)
    gelu = lambda v: .5 * v * (1 + np.tanh(0.7978845608 * (v + 0.044715 * v ** 3))); plain = dict(relu=lambda v: np.maximum(v, 0), gelu=gelu, geglu=gelu, silu=lambda v: v / (1 + np.exp(-v)), identity=lambda v: v, relu2=lambda v: np.maximum(v, 0) ** 2)
    for i in range(n):
        taken = order[i, :k]; w = p[i, taken]; w = (w / w.sum() if normalize_routing_weights else w) * routed_scaling_factor
        for j, f in zip(taken, w):
            g = w1[j].astype(np.float64) @ rows[i] + (b1[j] if b1 is not None else 0); l = 1.0
            if w3 is not None: l = w3[j].astype(np.float64) @ rows[i] + (b3[j] if b3 is not None else 0)
            elif swiglu_fusion == 1: g, l = g[::2], g[1::2]
            elif swiglu_fusion == 2: g, l = np.split(g, 2)
            if activation_type == "swiglu":
                if not swiglu_limit_after_activation: g = np.minimum(g, swiglu_limit)
                g = g / (1 + np.exp(-activation_alpha * g)); g = np.minimum(g, swiglu_limit) if swiglu_limit_after_activation else g; g = g * (np.clip(l, -swiglu_limit, swiglu_limit) + activation_beta)
            else: g = plain[activation_type](g) * l
            out[i] += f * (w2[j].astype(np.float64) @ g + (b2[j] if b2 is not None else 0))
    return [out.reshape(x.shape).astype(x.dtype)]

def moe(name, e=4, hidden=8, inner=12, lead=(2, 5), bias=True, gate=False, new=False, const=True, router=None, dtype=np.float32, **more):
    wide = 2 if more.get("swiglu_fusion") else 1; n = int(np.prod(lead)); t = lambda *s, scale=.5: normal(*s, scale=scale).astype(dtype)
    i = dict(input=t(*lead, hidden, scale=1), router_probs=t(n, e, scale=1) if router is None else router, fc1_experts_weights=t(e, wide * inner, hidden), fc1_experts_bias=t(e, wide * inner) if bias else None, fc2_experts_weights=t(e, hidden, inner), fc2_experts_bias=t(e, hidden) if bias else None,
        fc3_experts_weights=t(e, inner, hidden) if gate else None, fc3_experts_bias=t(e, inner) if gate and bias else None)
    mine = experts(*i.values(), **more); r = add(f"moe_{name}", "MoE", i, const=[k for k in i if "fc" in k] if const else (), instead=mine if new else None, **more)
    if not new and r: check(r, mine, f"moe_{name}")

moe("relu_bias"); moe("relu_top2", bias=False, k=2); moe("gelu", activation_type="gelu", k=2, normalize_routing_weights=1); moe("silu_packed_rows", activation_type="silu", lead=(7,), k=3); moe("identity_live", activation_type="identity", const=False, k=2)
moe("all_experts", k=4, normalize_routing_weights=1); moe("ties", k=2, router=np.array([[1, 1, 1, 0], [0, 2, 0, 2], [3, 3, 3, 3]], np.float32), lead=(3,)); moe("one_expert", e=1, activation_type="silu")
moe("swiglu", activation_type="swiglu", swiglu_fusion=1, k=2, normalize_routing_weights=1); moe("swiglu_numbers", activation_type="swiglu", swiglu_fusion=1, k=2, activation_alpha=1.3, activation_beta=1.0, swiglu_limit=.7); moe("fp16", activation_type="swiglu", swiglu_fusion=1, dtype=np.float16, k=2, normalize_routing_weights=1)
moe("swiglu_halves", activation_type="swiglu", swiglu_fusion=2, k=2, new=True); moe("swiglu_apart", activation_type="swiglu", gate=True, k=2, activation_beta=.5, swiglu_limit=1.0, new=True); moe("silu_gate", activation_type="silu", gate=True, bias=False, k=2, new=True); moe("relu2", activation_type="relu2", k=2, new=True)
moe("geglu", activation_type="geglu", swiglu_fusion=1, new=True); moe("geglu_halves", activation_type="geglu", swiglu_fusion=2, k=2, new=True); moe("swiglu_limit_after", activation_type="swiglu", swiglu_fusion=1, k=2, swiglu_limit=.3, swiglu_limit_after_activation=1, new=True)
moe("many_rows", e=6, hidden=16, inner=24, lead=(1, 300), k=2, activation_type="silu", normalize_routing_weights=1); moe("wide", e=3, hidden=70, inner=130, lead=(1, 3), k=2, activation_type="silu")

def stream(codes, bits):       # codes of a row one behind the other, the low bits first
    b = ((codes[..., None] >> np.arange(bits)) & 1).reshape(*codes.shape[:-1], -1); b = np.concatenate([b, np.zeros((*b.shape[:-1], -b.shape[-1] % 8), b.dtype)], -1); return np.packbits(b.astype(np.uint8), axis=-1, bitorder="little")

import ml_dtypes
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32); E4M3 = ml_dtypes.float8_e4m3fn; BF16 = ml_dtypes.bfloat16
def bank(quant, bits, block, e, rows, wide, zeros, scale_type, prepacked, exact=False):
    """(codes, scales, zero points, scale an expert) and the weights they stand for"""
    if quant == "int":
        codes = ints(0, 1 << bits, e, rows, wide); size = block or wide; count = -(-wide // size); scales = np.abs(normal(e, rows, count, scale=1.5 / (1 << bits))).astype(scale_type) + scale_type(.01); z = np.full((e, rows, count), 1 << (bits - 1))
        if zeros: z = ints(0, 1 << bits, e, rows, count)
        whole = (codes - np.repeat(z, size, 2)[:, :, :wide]) * np.repeat(scales.astype(np.float32), size, 2)[:, :, :wide]; packed = (stream(z, bits) if block else stream(z[:, :, 0], bits)) if zeros else None
        return stream(codes, bits), scales if block else scales[:, :, 0], packed, None, whole.astype(np.float32)
    if quant == "fp8":
        w = normal(e, rows, wide, scale=2).astype(E4M3)
        if not block: g = rng.uniform(.1, .5, e).astype(np.float32); return w, None, None, g, w.astype(np.float32) * g[:, None, None]
        scales = rng.uniform(.1, .5, (e, -(-rows // block), -(-wide // block))).astype(scale_type); return w, scales, None, None, w.astype(np.float32) * np.repeat(np.repeat(scales.astype(np.float32), block, 1)[:, :rows], block, 2)[:, :, :wide]
    size = 16 if quant == "nvfp4" else 32; codes = ints(0, 16, e, rows, wide); g = rng.uniform(.5, 1.5, e).astype(np.float32)
    if quant == "nvfp4": scales = rng.uniform(.05, .4, (e, rows, wide // size)).astype(E4M3); value = scales.astype(np.float32)
    else: scales = ints(123, 127, e, rows, wide // size, dtype=np.uint8); value = np.exp2(scales.astype(np.float32) - 127)
    whole = E2M1[codes] * np.repeat(value, size, 2) * g[:, None, None]; row_major = quant == "nvfp4" and prepacked == 1
    return (stream(codes, 4) if row_major else stream(codes.transpose(0, 2, 1), 4)).reshape(e, wide, rows // 2), scales, None, g, whole.astype(np.float32)

def qmoe(name, bits=4, block=0, zeros=False, e=4, hidden=32, inner=64, lead=(1, 6), k=2, bias=False, gate=False, new=False, const=True, quant="int", scale_type=np.float32, dtype=np.float32, own=None, bits2=None, prepacked=None, activation_type="silu", swiglu_fusion=0, normalize_routing_weights=1, **more):
    wide = 2 if swiglu_fusion else 1; n = int(np.prod(lead)); one = bank(quant, bits, block, e, wide * inner, hidden, zeros, scale_type, prepacked); two = bank(quant, bits2 or bits, block, e, hidden, inner, zeros, scale_type, prepacked); three = bank(quant, bits, block, e, inner, hidden, zeros, scale_type, prepacked) if gate else [None] * 5
    x, router = normal(*lead, hidden).astype(dtype), normal(n, e).astype(dtype); b = [normal(e, m, scale=.5).astype(dtype) if bias else None for m in (wide * inner, hidden)]; given = own(n, e).astype(dtype) if own else None
    more = dict(more, k=k, activation_type=activation_type, normalize_routing_weights=normalize_routing_weights, **(dict(swiglu_fusion=swiglu_fusion) if swiglu_fusion else {}))
    i = dict(input=x, router_probs=router, fc1_experts_weights=one[0], fc1_scales=one[1], fc1_experts_bias=b[0], fc2_experts_weights=two[0], fc2_scales=two[1], fc2_experts_bias=b[1], fc3_experts_weights=three[0], fc3_scales=three[1], fc3_experts_bias=None, fc1_zero_points=one[2], fc2_zero_points=two[2], fc3_zero_points=three[2],
        router_weights=given, fc1_global_scale=one[3], fc2_global_scale=two[3])
    mine = experts(x, router, one[4], b[0], two[4], b[1], three[4], router_weights=given, **more); a = dict(more, expert_weight_bits=8 if quant == "fp8" else bits)
    if block: a["block_size"] = block
    if bits2: a["fc2_expert_weight_bits"] = bits2
    if quant != "int": a["quant_type"] = quant
    if prepacked is not None: a["weights_prepacked"] = prepacked
    add(f"qmoe_{name}", "QMoE", i, const=[c for c in i if c.startswith("fc")] if const else (), instead=mine if new else None, exact=None if new else mine, rtol=1e-3, atol=1e-3 if dtype == np.float32 else 1e-2, **a)

for bits in (2, 4, 8):
    qmoe(f"{bits}bits", bits); qmoe(f"{bits}bits_zeros", bits, zeros=True); qmoe(f"{bits}bits_blocks", bits, 16, bias=True); qmoe(f"{bits}bits_blocks_zeros", bits, 32, zeros=True); qmoe(f"{bits}bits_swiglu", bits, 32, activation_type="swiglu", swiglu_fusion=1, activation_beta=1.0, swiglu_limit=7.0); qmoe(f"{bits}bits_live", bits, 16, zeros=True, const=False)
qmoe("3bits", 3, 32, activation_type="swiglu", swiglu_fusion=1, prepacked=0, dtype=np.float16, scale_type=np.float16); qmoe("3bits_live", 3, 32, const=False, new=True); qmoe("3bits_zeros", 3, 32, zeros=True, new=True); qmoe("3bits_and_8", 3, 64, hidden=64, bits2=8, new=True); qmoe("2bits_and_4", 2, 16, bits2=4, activation_type="relu", new=True)
qmoe("not_normalized", 4, 16, normalize_routing_weights=0, new=True); qmoe("own_weights", 4, 16, own=lambda n, e: rng.uniform(0, 1, (n, e)), normalize_routing_weights=0); qmoe("own_weights_normalized", 8, 16, own=lambda n, e: rng.uniform(0, 1, (n, e)), k=3)
qmoe("sigmoid", 4, 16, routing_type="sigmoid", routed_scaling_factor=2.5, new=True); qmoe("sigmoid_bias", 8, 0, routing_type="sigmoid", own=lambda n, e: normal(e), normalize_routing_weights=0, new=True); qmoe("swiglu_apart", 4, 16, gate=True, activation_type="swiglu", new=True); qmoe("silu_gate_zeros", 8, 0, gate=True, zeros=True, new=True)
qmoe("geglu", 4, 32, activation_type="geglu", swiglu_fusion=2, new=True); qmoe("fp16", 4, 32, dtype=np.float16, scale_type=np.float16); qmoe("bf16_scales", 4, 32, scale_type=BF16, new=True); qmoe("odd_rows", 4, 0, hidden=18, inner=26); qmoe("odd_rows_zeros", 2, 0, hidden=12, inner=20, zeros=True, k=1)
for q in ("fp4", "nvfp4", "wfp4afp8"): qmoe(q, quant=q, new=True); qmoe(f"{q}_swiglu", quant=q, activation_type="swiglu", swiglu_fusion=1, bias=True, new=True); qmoe(f"{q}_live", quant=q, const=False, new=True)
qmoe("nvfp4_by_rows", quant="nvfp4", prepacked=1, new=True); qmoe("fp8", quant="fp8", new=True); qmoe("fp8_live", quant="fp8", const=False, new=True); qmoe("fp8_blocks", quant="fp8", block=24, scale_type=np.float16, new=True); qmoe("fp8_blocks_of_10", quant="fp8", block=10, scale_type=BF16, gate=True, new=True); qmoe("fp8_blocks_live", quant="fp8", block=24, const=False, new=True)
qmoe("many_rows", 4, 32, e=6, lead=(1, 290), activation_type="swiglu", swiglu_fusion=1)

# ── Attention with caches of other kinds ──
def latent(name, heads=3, width=10, value=6, at=0, tokens=4, before=0, room=0, last=None, scale=.3, present=True, b=2):
    total = before + tokens; past = normal(b, 1, room or before, width) if before or room else None; last = [total - 1] * b if last is None else last
    i = dict(query=normal(b, tokens, heads * width), key=normal(b, tokens, width), past_kv=past, seqlens_k=np.array(last, np.int32), total_sequence_length=np.array(total, np.int32))
    q, k = i["query"].reshape(b, tokens, heads, width).astype(np.float64), i["key"]; cache = np.zeros((b, 1, max(total, room), width), np.float32); out = np.zeros((b, tokens, heads, value)); unset = []
    if past is not None: cache[:, :, :past.shape[2]] = past
    for e in range(b):
        first = 0 if total == tokens else last[e] + 1 - tokens; cache[e, 0, first:first + tokens] = k[e]
        for t in range(tokens):
            seen = min(first + t + 1, last[e] + 1); s = scale * q[e, t] @ cache[e, 0, :seen].T; p = np.exp(s - s.max(1, keepdims=True)); out[e, t] = p / p.sum(1, keepdims=True) @ cache[e, 0, :seen, at:at + value]
    add(f"latent_attention_{name}", "MultiHeadLatentAttention", i, 2 if present else 1, instead=[out.reshape(b, tokens, -1).astype(np.float32), cache][:2 if present else 1], num_heads=heads, scale=scale, v_head_size=value, v_offset=at)
latent("prompt"); latent("prompt_padded", last=[3, 1]); latent("step", tokens=1, before=5); latent("steps", tokens=3, before=4, at=2, value=8); latent("room", tokens=2, before=3, room=9); latent("uneven", tokens=1, before=5, room=8, last=[5, 3]); latent("no_present", tokens=2, before=3, present=False); latent("one_head", heads=1, tokens=5); latent("prompt_room", room=7)

def decoder(name, heads=2, hidden=12, b=2, before=3, room=6, mask=None, bias=False, added=None, beams=0, qk=False, cross=0, **more):
    w = hidden // heads; q = normal(b, 1, hidden); table = None
    if cross: k, v, past, now = normal(b, heads, cross, w), normal(b, heads, cross, w), (None, None), cross
    else: k, v, past, now = normal(b, 1, hidden), normal(b, 1, hidden), (normal(b, heads, room, w), normal(b, heads, room, w)), before + 1
    if beams: table = ints(0, beams, b // beams, beams, room, dtype=np.int32)
    i = dict(query=q, key=k, value=v, mask_index=np.array(mask, np.int32) if mask else None, attention_bias=normal(*added, 1, now) if added else None, past_key=past[0], past_value=past[1], past_sequence_length=None if cross else np.array([before], np.int32), beam_width=np.array([beams], np.int32) if beams else None, cache_indirection=table, bias=normal(3 * hidden) if bias else None)
    add(f"decoder_attention_{name}", "DecoderMaskedMultiHeadAttention", i, ["y", "", "", "qk"] if cross and qk else 1 if cross else ["y", "present_k", "present_v", "qk"] if qk else 3, num_heads=heads, output_qk=int(qk), **({} if cross else dict(past_present_share_buffer=1)), **more)
decoder("step"); decoder("first", before=0); decoder("last", before=5); decoder("mask", mask=[[1, 1, 0, 1], [0, 1, 1, 1]]); decoder("bias_scale", bias=True, scale=.2); decoder("added", added=(1, 1)); decoder("added_heads", added=(2, 2), mask=[[1, 0, 1, 1], [1, 1, 1, 1]]); decoder("scores", qk=True)
decoder("beams", b=6, beams=3); decoder("beams_all", b=4, beams=2, mask=[[1, 1, 0, 1], [0, 1, 1, 1], [1, 1, 1, 1], [1, 0, 0, 1]], added=(1, 2), bias=True, qk=True); decoder("cross", cross=5); decoder("cross_mask", cross=4, mask=[[1, 1, 0, 1], [0, 1, 1, 1]], bias=True, qk=True)

def sparse(name, heads=4, keys=2, width=8, b=2, tokens=40, before=0, room=64, block=16, layouts=None, lengths=None, packed=False, rotary=False, **more):
    side = room // block; total = before + tokens; layouts = layouts or [np.tril(np.ones((side, side), int))]; rows = np.stack([np.concatenate([[0], np.cumsum(l.sum(1))]) for l in layouts]); most = rows[:, -1].max(); cols = np.stack([np.pad(np.nonzero(l)[1], (0, most - l.sum()), constant_values=-1) for l in layouts])
    q, k, v = normal(b, tokens, heads * width), normal(b, tokens, keys * width), normal(b, tokens, keys * width); angles = np.outer(np.arange(room), 1 / 10000 ** (np.arange(0, width, 2) / width)); past = [normal(b, keys, room, width) for _ in range(2)]
    i = dict(query=np.concatenate([q, k, v], 2) if packed else q, key=None if packed else k, value=None if packed else v, past_key=past[0], past_value=past[1], block_row_indices=rows.astype(np.int32), block_col_indices=cols.astype(np.int32), total_sequence_length=np.array(total, np.int32), key_total_sequence_lengths=np.array(lengths or [total] * b, np.int32),
        cos_cache=np.cos(angles).astype(np.float32) if rotary else None, sin_cache=np.sin(angles).astype(np.float32) if rotary else None)
    # what ONNX Runtime demands is that a caller hands in the same memory twice, which a graph's inputs and outputs are not: attention with a mask of its own, checked in the generator's other cases, says the same
    made = sparse_reference(q, k, v, past, layouts, total, lengths or [total] * b, block, rotary, heads, keys, width, **more); add(f"sparse_attention_{name}", "SparseAttention", i, 3, instead=made, num_heads=heads, kv_num_heads=keys, sparse_block_size=block, do_rotary=int(rotary), **more)

def sparse_reference(q, k, v, past, layouts, total, lengths, block, rotary, heads, keys, width, scale=0.0, rotary_interleaved=0):
    b, tokens = q.shape[:2]; pk, pv = (p.copy() for p in past); out = np.zeros((b, tokens, heads, width)); scale = scale or 1 / np.sqrt(width)
    def turn(x, at):
        a = at[:, None] / 10000 ** (np.arange(0, width, 2) / width); c, s = np.cos(a), np.sin(a); x1, x2 = (x[:, ::2], x[:, 1::2]) if rotary_interleaved else np.split(x, 2, 1); y = [x1 * c - x2 * s, x2 * c + x1 * s]; return np.stack(y, 2).reshape(x.shape) if rotary_interleaved else np.concatenate(y, 1)
    for e in range(b):
        first = 0 if total == tokens else lengths[e] - tokens; at = np.arange(first, first + tokens); kk, vv, qq = k[e].reshape(tokens, keys, width), v[e].reshape(tokens, keys, width), q[e].reshape(tokens, heads, width)
        for g in range(keys): pk[e, g, at] = turn(kk[:, g], at) if rotary else kk[:, g]; pv[e, g, at] = vv[:, g]
        for h_ in range(heads):
            own = h_ * keys // heads; x = turn(qq[:, h_], at) if rotary else qq[:, h_]; l = layouts[h_ % len(layouts)]
            for t in range(tokens):
                if at[t] >= lengths[e]: continue
                seen = np.array([j for j in range(at[t] + 1) if l[at[t] // block, j // block]]); s = scale * pk[e, own, seen].astype(np.float64) @ x[t]; p = np.exp(s - s.max()); out[e, t, h_] = (p / p.sum()) @ pv[e, own, seen]
    return [out.reshape(b, tokens, -1).astype(np.float32), pk, pv]
A = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 1, 1, 1]]); C_ = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 0, 1, 1]])
sparse("dense"); sparse("two_layouts", layouts=[A, C_]); sparse("step", tokens=1, before=50, layouts=[A, C_]); sparse("steps_rotary", tokens=5, before=30, layouts=[C_], rotary=True, scale=.2); sparse("uneven", tokens=2, before=40, lengths=[42, 35], layouts=[A, C_], rotary=True, rotary_interleaved=1); sparse("packed", packed=True, layouts=[A], tokens=64)

for size, lead, pre, post in ((8, (3,), 0, 0), (16, (2, 3), 1, 1), (1, (2,), 1, 1), (64, (5,), 0, 1), (4096, (1,), 1, 0), (2, (3,), 0, 0), (512, (2,), 1, 1)):
    wide = size * (1 if size >= 512 else 3); x = normal(*lead, wide); one = np.sign(normal(wide)) if pre else None; two = normal(wide) if post else None; y = (x * (one if pre else 1)).astype(np.float64).reshape(-1, size)
    m = np.array([[1.0]])
    while len(m) < size: m = np.block([[m, m], [m, -m]])
    y = (y @ m / np.sqrt(size)).reshape(x.shape) * (two if post else 1); add(f"hadamard_{size}", "FastWalshHadamard", dict(X=x, pre_scale=one, post_scale=two), instead=[y.astype(np.float32)], block_size=size)

# ── Recurrent layers with all their options ──
def layer(name, op, gates, time=5, b=3, wide=4, hidden=3, both=False, way=None, bias=True, lens=None, start=False, peep=False, names=None, out=None, **a):
    d = 2 if both else 1; way = "bidirectional" if both else way; attn = op == "AttnLSTM"; memory, depth, inner, mix = 6, 5, 4, a.pop("mix", 0); seen = wide + ((mix or depth) if attn else 0)
    i = dict(X=normal(time, b, wide), W=normal(d, gates * hidden, seen, scale=.7), R=normal(d, gates * hidden, hidden, scale=.6), B=normal(d, 2 * gates * hidden, scale=.4) if bias else None, sequence_lens=np.array(lens, np.int32) if lens else None, initial_h=normal(d, b, hidden, scale=.8) if start else None)
    if gates == 4: i.update(initial_c=normal(d, b, hidden, scale=.8) if start else None, P=normal(d, 3 * hidden, scale=.5) if peep else None)
    if attn: i.update(QW=normal(d, hidden, inner), MW=normal(d, depth, inner), V=normal(d, inner), M=normal(b, memory, depth), memory_seq_lens=np.array(a.pop("ends"), np.int32) if "ends" in a else None, AW=normal(d, depth + hidden, mix) if mix else None)
    if way: a["direction"] = way
    if names: a["activations"] = names
    add(f"{op.lower()}_{name}", op, i, out or (3 if gates == 4 else 2), domain=MS if attn else "", hidden_size=hidden, **a)
for op, gates, f in (("RNN", 1, ["Relu"]), ("GRU", 3, ["HardSigmoid", "Softsign"]), ("LSTM", 4, ["HardSigmoid", "Softsign", "Relu"])):
    layer("lengths", op, gates, lens=[5, 2, 3]); layer("lengths_reverse", op, gates, lens=[4, 1, 5], way="reverse", start=True); layer("lengths_both", op, gates, lens=[3, 5, 0], both=True, start=True); layer("clip", op, gates, clip=.6, start=True); layer("functions", op, gates, names=f); layer("lengths_same", op, gates, lens=[5, 5, 5])
    layer("functions_both", op, gates, names=f + ["Sigmoid"] * len(f), both=True, start=True); layer("no_bias_clip", op, gates, bias=False, clip=.3, lens=[2, 5, 4]); layer("last_only", op, gates, lens=[2, 5, 4], out=["", "Y_h"]); layer("one_step", op, gates, time=1, lens=[1, 0, 1], start=True)
for f, alpha, beta in ((["Affine"], [.4], [.1]), (["LeakyRelu"], [.2], None), (["LeakyRelu"], None, None), (["ThresholdedRelu"], [.3], None), (["ScaledTanh"], [.7], [1.3]), (["Elu"], [.5], None), (["Softplus"], None, None), (["HardSigmoid"], [.3], [.4]), (["Sigmoid"], None, None)):
    layer(f"{f[0].lower()}{'' if alpha else '_default'}", "RNN", 1, names=f, **({} if alpha is None else dict(activation_alpha=alpha)), **({} if beta is None else dict(activation_beta=beta)))
layer("numbers", "LSTM", 4, both=True, names=["HardSigmoid", "LeakyRelu", "Tanh", "Sigmoid", "ScaledTanh", "Affine"], activation_alpha=[.3, .1, .6, .9], activation_beta=[.4, 1.2, .05]); layer("numbers", "GRU", 3, both=True, names=["HardSigmoid", "Elu", "Sigmoid", "ScaledTanh"], activation_alpha=[.3, .7, .6], activation_beta=[.4, 1.2])
layer("coupled", "LSTM", 4, input_forget=1, start=True); layer("coupled_peepholes", "LSTM", 4, input_forget=1, peep=True, lens=[5, 3, 4]); layer("peepholes_clip", "LSTM", 4, peep=True, clip=.8, both=True, start=True); layer("peepholes_no_bias", "LSTM", 4, peep=True, bias=False, lens=[1, 5, 4], way="reverse")
layer("reset_last", "GRU", 3, linear_before_reset=1, lens=[5, 2, 3], both=True, start=True); layer("reset_last_clip", "GRU", 3, linear_before_reset=1, clip=.4); layer("reset_last_no_bias", "GRU", 3, linear_before_reset=1, bias=False, names=["Sigmoid", "Relu"])
layer("plain", "AttnLSTM", 4); layer("mixed", "AttnLSTM", 4, mix=3, ends=[6, 2, 4]); layer("lengths", "AttnLSTM", 4, lens=[5, 2, 3], ends=[1, 6, 3], mix=5, start=True); layer("both", "AttnLSTM", 4, both=True, lens=[4, 5, 1], mix=4, ends=[6, 5, 2]); layer("reverse", "AttnLSTM", 4, way="reverse", bias=False); layer("peepholes", "AttnLSTM", 4, peep=True, clip=1.0, start=True); layer("coupled", "AttnLSTM", 4, input_forget=1, mix=2, names=["HardSigmoid", "Tanh", "Softsign"])

# ── Weights in GGUF's formats, and in blobs of 4 bits ──
FORMATS = {"f32": (0, 1, 4), "f16": (1, 1, 2), "q4_0": (2, 32, 18), "q5_0": (6, 32, 22), "q8_0": (8, 32, 34), "q5_k": (13, 256, 176), "q6_k": (14, 256, 210), "iq3_xxs": (18, 256, 98), "iq4_nl": (20, 32, 18), "iq4_xs": (23, 256, 136), "bf16": (30, 1, 2), "nvfp4": (40, 64, 36), "q2_0": (42, 64, 18)}
def packed_rows(kind, rows, wide):
    """Random blocks with scales of a usual size, and their values as ONNX Runtime decodes them."""
    number, block, size = FORMATS[kind]; n = rows * wide // block
    if block == 1: raw = {"f32": lambda v: v.astype("<f4"), "f16": lambda v: v.astype("<f2"), "bf16": lambda v: (v.astype("<f4").view("<u4") >> 16).astype("<u2")}[kind](normal(rows * wide)); data = np.frombuffer(raw.tobytes(), np.uint8).reshape(rows, -1)
    else:
        b = rng.integers(0, 256, (n, size), dtype=np.uint8); scales = np.frombuffer(rng.uniform(.002, .05, (n, 2)).astype("<f2").tobytes(), np.uint8).reshape(n, 4)
        if kind == "nvfp4": b[:, :4] = rng.integers(0, 80, (n, 4)); b[::3, 1] = 0; b[::4, 2] = 5
        elif kind == "q6_k": b[:, 208:] = scales[:, :2]
        else: b[:, :4 if kind == "q5_k" else 2] = scales[:, :4 if kind == "q5_k" else 2]
        data = b.reshape(rows, -1)
    if kind == "nvfp4":
        table = np.array([0, 1, 2, 3, 4, 6, 8, 12]) * .5; e, m = b[:, :4] >> 3, b[:, :4] & 7; s = np.where((b[:, :4] == 0) | (b[:, :4] == 127), 0, np.where(e == 0, m * 2.0 ** -9, (1 + m / 8) * 2.0 ** (e.astype(int) - 7)))
        q = b[:, 4:].reshape(n, 4, 8); codes = np.concatenate([q & 15, q >> 4], 2); return data, ((table[codes & 7] * np.where(codes & 8, -1, 1)) * s[:, :, None]).reshape(rows, wide).astype(np.float32)
    node = h.make_node("GatherPacked", ["d", "i"], ["y"], domain=MS, K=wide, packed_type=number, output_dtype=1)
    if kind == "q2_0": q = b[:, 2:]; codes = np.stack([q >> s & 3 for s in (0, 2, 4, 6)], 2).reshape(n, 64); return data, ((codes.astype(np.float32) - 1) * b[:, :2].copy().view("<f2").astype(np.float32)).reshape(rows, wide)
    m = h.make_model(h.make_graph([node], "g", [h.make_tensor_value_info("d", TensorProto.UINT8, data.shape), h.make_tensor_value_info("i", TensorProto.INT64, [rows])], [h.make_tensor_value_info("y", TensorProto.FLOAT, None)]), opset_imports=[h.make_opsetid("", 21), h.make_opsetid(MS, 1)], ir_version=10)
    return data, ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, dict(d=data, i=np.arange(rows)))[0]
for kind, (number, block, size) in FORMATS.items():
    wide = max(block, 64) * (1 if block == 256 else 2); data, value = packed_rows(kind, 7, wide); pick = np.array([[3, 0, 6], [-1, 7, 2]]); there = np.where((pick < 0) | (pick >= 7), 0, pick)
    for const in (True, False): add(f"gather_packed_{kind}{'' if const else '_fed'}", "GatherPacked", dict(data=data, indices=pick), const=["data"] if const else (), instead=[value[there]] if kind in ("nvfp4", "q2_0") else None, K=wide, packed_type=number, output_dtype=1)
    for rows in (1, 5): x = normal(rows, wide); add(f"matmul_packed_{kind}_{rows}", "MatMulPacked", dict(A=x, B=data), const=["B"], instead=[(x.astype(np.float64) @ value.T.astype(np.float64)).astype(np.float32)], atol=2e-4, K=wide, N=7, packed_type=number)
add("gather_packed_bf16_out", "GatherPacked", dict(data=data, indices=np.array([5, 1], np.int32)), const=["data"], instead=[value[[5, 1]]], K=wide, packed_type=42); data, value = packed_rows("q8_0", 6, 128); x = normal(2, 3, 128); y = x.astype(np.float64) @ value.T
add("matmul_packed_fed", "MatMulPacked", dict(A=x, B=data), instead=[y.astype(np.float32)], atol=2e-4, K=128, N=6, packed_type=8)
for act, v in (("relu2", np.maximum(y, 0) ** 2), ("silu", y / (1 + np.exp(-y))), ("softcap", 2.5 * np.tanh(y / 2.5)), ("swish", y / (1 + np.exp(-y)))): add(f"matmul_packed_{act}", "MatMulPacked", dict(A=x, B=data), const=["B"], instead=[v.astype(np.float32)], atol=5e-4, K=128, N=6, packed_type=8, activation_type=act, **(dict(softcap=2.5) if act == "softcap" else {}))
m = np.array([[1.0]])
while len(m) < 32: m = np.block([[m, m], [m, -m]])
signs = np.sign(normal(128)); turned = ((x * signs).reshape(-1, 32) @ m / np.sqrt(32)).reshape(x.shape); add("matmul_packed_hadamard", "MatMulPacked", dict(A=x, B=data, global_scale=None, trellis_pre=None, trellis_post=None, input_hadamard_signs=signs), const=["B"], instead=[(turned @ value.T).astype(np.float32)], atol=2e-4, K=128, N=6, packed_type=8, input_hadamard_block_size=32)
data, value = packed_rows("nvfp4", 5, 64); x = normal(4, 64); add("matmul_packed_scaled", "MatMulPacked", dict(A=x, B=data, global_scale=np.array(.37, np.float32)), const=["B"], instead=[(x @ value.T * .37).astype(np.float32)], atol=2e-4, K=64, N=5, packed_type=40)

for kind, block, size, inner in ((0, 32, 20, 64), (0, 32, 20, 45), (1, 32, 21, 64), (1, 32, 21, 70), (2, 64, 36, 100)):
    n = 6; blocks = -(-inner // block); b = rng.integers(0, 256, (n * blocks, size), dtype=np.uint8); b[:, :4] = np.frombuffer(rng.uniform(.01, .1, n * blocks).astype("<f4").tobytes(), np.uint8).reshape(-1, 4); at = 4
    if kind == 1: b[:, 4] = rng.integers(0, 16, n * blocks); at = 5
    q = b[:, at:].reshape(n * blocks, -1, 16); codes = np.concatenate([q & 15, q >> 4], 2).reshape(n, blocks * block).astype(np.float64); zero = b[:, 4].astype(float) if kind == 1 else np.full(n * blocks, 8.0); w = ((codes.reshape(n * blocks, block) - zero[:, None]) * b[:, :4].copy().view("<f4").astype(np.float64)).reshape(n, -1)[:, :inner]
    x = normal(2, 3, inner); add(f"matmul_fp_q4_{kind}_{inner}", "MatMulFpQ4", dict(A=x, B=b.reshape(-1), B_shape=np.array([inner, n])), const=["B", "B_shape"], **(dict(instead=[(x @ w.T).astype(np.float32)]) if kind == 2 else dict(exact=[(x @ w.T).astype(np.float32)])), atol=2e-4, blk_quant_type=kind)

# ── What Stable Diffusion, T5, Gemma and Fourier exports use: ONNX Runtime has these on graphics cards only, so the values are numpy's ──
import math
def erf(x): return np.vectorize(math.erf)(x)
def f32(*values): return [np.asarray(v).astype(np.float32) for v in values]
def group_norm(x, gamma, beta, groups, eps, silu):      # channels last
    n, c = x.shape[0], x.shape[-1]; g = x.astype(np.float64).reshape(n, -1, groups, c // groups); mean = g.mean((1, 3), keepdims=True); var = g.var((1, 3), keepdims=True)
    y = ((g - mean) / np.sqrt(var + eps)).reshape(x.shape) * gamma + beta; return y / (1 + np.exp(-y)) if silu else y
for name, groups, silu, last, eps in (("last", 4, 0, None, None), ("last_silu", 2, 1, 1, 1e-3), ("first", 4, 0, 0, None), ("first_silu", 8, 1, 0, 1e-6)):
    x = normal(2, 3, 5, 8, scale=2.0) + .5; gamma, beta = normal(8), normal(8); turn = (lambda v: v) if last != 0 else (lambda v: v.transpose(0, 3, 1, 2)); more = {**({} if last is None else dict(channels_last=last)), **({} if eps is None else dict(epsilon=eps))}
    add(f"group_norm_{name}", "GroupNorm", dict(X=turn(x), gamma=gamma, beta=beta), instead=f32(turn(group_norm(x, gamma, beta, groups, eps or 1e-5, silu))), groups=groups, activation=silu, **more)
    for skip_name, skip in (("whole", normal(2, 3, 5, 8)), ("channels", normal(2, 1, 1, 8)), ("flat", normal(2, 8))):
        for biased in (True, False):
            bias = normal(8) if biased else None; s = x + (skip.reshape(2, 1, 1, 8) if skip.ndim == 2 else skip) + (bias if biased else 0); both = biased == (skip_name != "whole"); given = skip if skip.ndim == 2 else turn(skip)
            add(f"skip_group_norm_{name}_{skip_name}{'_bias' if biased else ''}", "SkipGroupNorm", dict(X=turn(x), gamma=gamma, beta=beta, skip=given, bias=bias), 2 if both else 1, instead=f32(turn(group_norm(s, gamma, beta, groups, eps or 1e-5, silu)), turn(s))[:2 if both else 1], groups=groups, activation=silu, **more)
x, bias = normal(2, 5, 12), normal(12); s = (x + bias).astype(np.float64); add("bias_split_gelu", "BiasSplitGelu", dict(X=x, bias=bias), instead=f32(s[..., :6] * s[..., 6:] * .5 * (1 + erf(s[..., 6:] / np.sqrt(2)))))
x, bias, skip = normal(2, 5, 12), normal(12), normal(2, 5, 12); add("bias_add", "BiasAdd", dict(X=x, bias=bias, skip=skip), instead=f32(x + bias + skip))
def soft(v): e = np.exp(v - v.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
for name, shape, axis, inner in (("inner", (3, 1, 1, 6), -1, 1), ("outer", (1, 1, 5, 6), 3, 0), ("from_two", (3, 1, 5, 6), 2, 1), ("default_axis", (1, 4, 5, 6), None, 0)):
    x, bias = normal(3, 4, 5, 6), normal(*shape, scale=3.0); at = 1 if axis is None else axis % 4; s = (x + bias).astype(np.float64); add(f"bias_softmax_{name}", "BiasSoftmax", dict(data=x, bias=bias), instead=f32(soft(s.reshape(s.shape[:at] + (-1,))).reshape(s.shape)), is_inner_broadcast=inner, **({} if axis is None else dict(axis=axis)))
def conv_last(x, w, b, strides=(1, 1), dilations=(1, 1), pads=(0, 0, 0, 0), group=1):     # weights [out, height, width, in / group]
    x = np.pad(x.astype(np.float64), ((0, 0), (pads[0], pads[2]), (pads[1], pads[3]), (0, 0))); m, kh, kw, each = w.shape; h, wd = ((x.shape[1 + i] - dilations[i] * (w.shape[1 + i] - 1) - 1) // strides[i] + 1 for i in (0, 1)); y = np.zeros((x.shape[0], h, wd, m))
    for i in range(h):
        for j in range(wd):
            part = x[:, i * strides[0]:i * strides[0] + dilations[0] * kh:dilations[0], j * strides[1]:j * strides[1] + dilations[1] * kw:dilations[1]]
            for c in range(m): g = c // (m // group); y[:, i, j, c] = (part[..., g * each:(g + 1) * each] * w[c]).sum((1, 2, 3)) + (0 if b is None else b[c])
    return y
for name, group, biased, more in (("plain", 1, True, dict(pads=[1, 1, 1, 1])), ("strides", 1, False, dict(strides=[2, 1], dilations=[1, 2])), ("groups", 2, True, dict(pads=[1, 0, 1, 0])), ("depthwise", 4, True, dict(pads=[1, 1, 1, 1]))):
    x, w, b = normal(2, 7, 9, 4), normal(8, 3, 3, 4 // group), normal(8) if biased else None; y = conv_last(x, w, b, group=group, **more)
    for const in (True, False): add(f"nhwc_conv_{name}{'' if const else '_fed'}", "NhwcConv", dict(X=x, W=w, B=b), const=(["W", "B"] if biased else ["W"]) if const else (), instead=f32(y), group=group, kernel_shape=[3, 3], **more)

def product(a, b, conj):
    a, b = a[..., 0].astype(np.complex128) + 1j * a[..., 1], b[..., 0].astype(np.complex128) + 1j * b[..., 1]; c = a * (b.conj() if conj else b); return np.stack([c.real, c.imag], -1)
for op, conj in (("ComplexMul", False), ("ComplexMulConj", True)):
    for name, sa, sb in (("same", (3, 4, 2), (3, 4, 2)), ("wide", (2, 3, 1, 5, 2), (3, 4, 1, 2)), ("one", (4, 3, 2), (1, 2)), ("left", (1, 3, 2), (4, 1, 2))): a, b = normal(*sa), normal(*sb); add(f"{op.lower()}_{name}", op, dict(A=a, B=b), instead=f32(product(a, b, conj)))
for name, shape, dims in (("even", (3, 16), 1), ("odd", (2, 3, 15), 1), ("batch", (2, 1, 3, 8), None), ("two", (2, 6, 10), 2), ("three", (4, 6, 8), 3)):
    x = normal(*shape); d = dims or 1; axes = tuple(range(-d, 0)); y = np.fft.rfftn(x.astype(np.float64), axes=axes); add(f"rfft_{name}", "Rfft", dict(X=x), instead=f32(np.stack([y.real, y.imag], -1)), atol=1e-4, **({} if dims is None else dict(signal_ndim=dims, normalized=0, onesided=1)))
    y = y.astype(np.complex64); n = 2 * (y.shape[-1] - 1); add(f"irfft_{name}", "Irfft", dict(X=np.stack([y.real, y.imag], -1)), instead=f32(np.fft.irfftn(y, s=shape[-d:-1] + (n,), axes=axes)), atol=1e-5, signal_ndim=d)
emb, q, qr, k, kr = normal(2, 5, 8, scale=20.0), *(normal(2, 3, 5, 8) for _ in range(4)); e = emb.astype(np.float64)[:, None]; both = f32(q * np.cos(e) + qr * np.sin(e), k * np.cos(e) + kr * np.sin(e))
add("gemma_rotary", "GemmaRotaryEmbedding", dict(emb=emb, q=q, q_rot=qr, k=k, k_rot=kr), 2, instead=both, atol=2e-5)

def buckets(q, k, n, far, both):        # transformers' T5Attention._relative_position_bucket
    at = np.arange(k)[None] - np.arange(q)[:, None]; out = 0; v = at
    if both: n //= 2; out = (v > 0) * n; v = np.abs(v)
    else: v = -np.minimum(v, 0)
    exact = n // 2; large = exact + (np.log(np.maximum(v, 1).astype(np.float32) / np.float32(exact)) / np.float32(math.log(far / exact)) * (n - exact)).astype(int); return out + np.where(v < exact, v, np.minimum(large, n - 1))
for name, q, k, n, heads, far, both, const in (("decoder", 9, 9, 32, 3, 128, 0, True), ("encoder", 40, 40, 32, 2, 128, 1, True), ("far", 300, 300, 32, 1, 128, 1, False), ("few", 12, 12, 8, 4, 20, 0, False), ("uneven", 5, 30, 16, 2, 24, 1, True)):
    table = normal(n, heads); at = buckets(q, k, n, far, both); want = table.reshape(-1)[(np.arange(heads) * n)[:, None, None] + at][None]
    add(f"relative_position_bias_{name}", "RelativePositionBias", dict(bias_table=table, query_length=np.array([q]), key_length=np.array([k])), const=["query_length", "key_length"] if const else (), instead=[want], max_distance=far, is_bidirectional=both)
q, qb, rel, w, b, eco = normal(2, 5, 12), normal(12), normal(1, 3, 5, 5), normal(4, 8), normal(8), normal(1, 3, 1, 1); g = ((q + qb).reshape(2, 5, 3, 4).transpose(0, 2, 1, 3).astype(np.float64) @ w + b).reshape(2, 3, 5, 2, 4).sum(-1); g = 1 / (1 + np.exp(-g))
add("gated_relative_position_bias", "GatedRelativePositionBias", dict(query_layer=q, query_bias=qb, rel_pos=rel, weight=w, bias=b, eco_a=eco), instead=f32((g[..., :1] * (g[..., 1:] * eco - 1) + 2) * rel), num_heads=3)
for name, two, more in (("two", True, {}), ("halves", False, {}), ("limits", True, dict(limit=.7, activation_alpha=1.7, activation_beta=1.0)), ("halves_limits", False, dict(limit=1.1, activation_beta=.5)), ("tail", True, dict(activation_alpha=60.0))):
    g, u = normal(3, 4, 6, scale=2.0), normal(3, 4, 6, scale=2.0); a, lim = more.get("activation_alpha", 1.0), more.get("limit", 0); gg, uu = (np.minimum(g, lim), np.clip(u, -lim, lim)) if lim > 0 else (g, u); gg = gg.astype(np.float64)
    add(f"swiglu_{name}", "SwiGLU", dict(gate=g, up=u) if two else dict(gate=np.concatenate([g, u], -1)), instead=f32(gg / (1 + np.exp(-a * gg)) * (uu + more.get("activation_beta", 0.0))), **more)

# ── Fused operators that are nothing but others in one, which ONNX Runtime has for DirectML, WebGPU or CUDA only ──
def gelu_tanh(x): return .5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + .044715 * x ** 3)))
def nbits(rows, columns, block=32):      # 4 bits, 8 is zero
    blocks = (columns + block - 1) // block; codes = rng.integers(0, 16, (rows, blocks, block)).astype(np.uint8); scales = (np.abs(normal(rows, blocks)) * .1 + .01).astype(np.float32)
    return codes[..., ::2] | codes[..., 1::2] << 4, scales, ((codes.astype(np.float64) - 8) * scales[..., None]).reshape(rows, -1)[:, :columns]
def rms(x, scale, eps): return x / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + eps) * scale
a, b = normal(2, 5, 4), normal(2, 6, 5); add("fused_matmul_activation", "FusedMatMulActivation", dict(A=a, B=b), instead=f32(np.maximum(.5 * a.transpose(0, 2, 1) @ b.transpose(0, 2, 1), 0)), transA=1, transB=1, alpha=.5, activation="Relu")
add("fused_matmul_activation_leaky", "FusedMatMulActivation", dict(A=a, B=(b := normal(4, 3))), instead=f32(np.where(a @ b > 0, a @ b, .2 * (a @ b)).astype(np.float64)), activation="LeakyRelu", activation_alpha=.2)
for biased in (True, False): x, w, b = normal(2, 5, 6), normal(6, 7), normal(7) if biased else None; add(f"gemm_fast_gelu{'_bias' if biased else ''}", "GemmFastGelu", dict(X=x, W=w, bias=b), instead=f32(gelu_tanh(x.astype(np.float64) @ w + (b if biased else 0))))
for name, group, z, activation in (("plain", 1, False, None), ("relu", 2, False, "Relu"), ("sum_relu", 1, True, "Relu"), ("sum", 4, True, None), ("clip", 1, True, "Clip")):
    x, w, b = normal(2, 7, 9, 4), normal(8, 3, 3, 4 // group), normal(8); more = dict(pads=[1, 1, 1, 1], strides=[2, 1]); y = conv_last(x, w, b, group=group, **more); zz = normal(*y.shape) if z else None; y = y + (zz if z else 0)
    y = np.maximum(y, 0) if activation == "Relu" else np.clip(y, -.5, 1.5) if activation == "Clip" else y; extra = {} if activation is None else dict(activation=activation) | (dict(activation_params=[-.5, 1.5]) if activation == "Clip" else {})
    add(f"nhwc_fused_conv_{name}", "NhwcFusedConv", dict(X=x, W=w.transpose(0, 3, 1, 2), B=b, Z=zz), const=["W", "B"], instead=f32(y), group=group, kernel_shape=[3, 3], **more, **extra)
for dtype in (np.uint8, np.int8):
    low, high = np.iinfo(dtype).min, np.iinfo(dtype).max + 1; a, b = rng.integers(low, high, (3, 4, 5)).astype(dtype), rng.integers(low, high, (4, 1)).astype(dtype); za, zb = np.array(high - 100, dtype), np.array(low + 7, dtype); whole = a.astype(np.int32), b.astype(np.int32)
    add(f"mul_integer_{dtype.__name__}", "MulInteger", dict(A=a, A_zero_point=za, B=b, B_zero_point=zb), instead=[(whole[0] - int(za)) * (whole[1] - int(zb))]); add(f"mul_integer_{dtype.__name__}_no_zero", "MulInteger", dict(A=a, A_zero_point=None, B=b), instead=[whole[0] * whole[1]])
    for keep in (0, 1): add(f"reduce_sum_integer_{dtype.__name__}_{keep}", "ReduceSumInteger", dict(data=a), instead=[whole[0].sum((0, 2), keepdims=bool(keep)).astype(np.int32)], axes=[0, 2], keepdims=keep)
w, at = normal(11, 6), rng.integers(0, 11, (2, 5)).astype(np.int64); add("torch_embedding", "TorchEmbedding", dict(weight=w, indices=at, padding_idx=np.array(3, np.int64), scale_grad_by_freq=np.array(False)), instead=[w[at]])
a, b = normal(3, 4), normal(5); bad = a.copy(); bad[2, 1] = np.nan; big = b.copy(); big[3] = -np.inf
for name, given, want, more in (("yes", (a, b), True, {}), ("nan", (bad, b), False, {}), ("inf", (a, big), False, {}), ("inf_not_asked", (a, big), True, dict(isnan_only=1)), ("nan_not_asked", (bad, b), True, dict(isinf_only=1)), ("one", (big,), False, {})):
    add(f"is_all_finite_{name}", "IsAllFinite", {f"x{i}": v for i, v in enumerate(given)}, instead=[np.array(want)], **more)
x, skip, scale = normal(2, 5, 40), normal(2, 5, 40), np.abs(normal(40)); products = [nbits(r, 40) for r in (24, 24, 16, 16)]; biases = [normal(24), normal(24), normal(16), normal(16)]
for name, skipped, normed, biased in (("plain", False, False, False), ("norm", False, True, True), ("skip", True, True, False), ("skip_bias", True, True, True)):
    s = x + skip if skipped else x; hidden = rms(s, scale, 1e-5) if normed else s.astype(np.float64); B = [b if biased else None for b in biases]; y = [hidden @ products[i][2].T + (biases[i] if biased else 0) for i in range(4)]
    head = dict(A=x, skip=skip if skipped else None, norm_scale=scale if normed else None); parts = lambda order, names: {k: v for i, nm in zip(order, names) for k, v in ((f"{nm}_B", products[i][0]), (f"{nm}_scales", products[i][1]), (f"{nm}_bias", B[i]))}; fixed = lambda names: [f"{nm}_{p}" for nm in names for p in ("B", "scales") + (("bias",) if biased else ())]
    add(f"matmul_nbits_mlp_{name}", "MatMulNBitsMlp", {**head, **parts((0, 1), ("gate", "up"))}, 2 if skipped else 1, const=fixed(("gate", "up")), instead=f32(y[0] / (1 + np.exp(-y[0])) * y[1], s)[:2 if skipped else 1], K=40, N=24, bits=4, block_size=32, activation="silu")
    if normed: add(f"matmul_nbits_qkv_{name}", "MatMulNBitsQkv", {**head, **parts((0, 2, 3), "qkv")}, 4 if skipped else 3, const=fixed("qkv"), instead=f32(y[0], y[2], y[3], s)[:4 if skipped else 3], K=40, Nq=24, Nkv=16, bits=4, block_size=32)
x, w = normal(2, 5, 6), normal(6, 3 + 2 * 7); p = x.astype(np.float64) @ w; g, u = np.minimum(p[..., 3:10], 1.5), np.clip(p[..., 10:], -1.5, 1.5); add("router_gate_up_proj", "RouterGateUpProj", dict(X=x, W=w), 2, instead=f32(p[..., :3], g / (1 + np.exp(-g)) * (u + 1)), router_size=3, limit=1.5, activation_beta=1.0)
x, b, r = normal(2, 5, 6), normal(6), normal(2, 5, 6)
for op in ("BiasDropout", "BitmaskBiasDropout"): add(op.lower(), op, dict(data=x, bias=b, residual=r, ratio=np.array(.5, np.float32), training_mode=np.array(False)), instead=f32(x + b + r)); add(op.lower() + "_no_residual", op, dict(data=x, bias=b), instead=f32(x + b))
add("bitmaskdropout", "BitmaskDropout", dict(data=x, ratio=np.array(.5, np.float32)), instead=[x])

# ── ONNX's Conv where the standard's own cases have none: volumes, and a dilated kernel that keeps the size ──
def conv(name, x, w, bias=True, **a):
    given, right = dict(X=x, W=w, B=normal(w.shape[0]) if bias else None), None
    if "auto_pad" in a and "dilations" in a:       # ONNX Runtime refuses the two together: the same with the padding the standard's formula gives
        n, d = x.ndim - 2, a["dilations"]; steps = a.get("strides", [1] * n); all = [max(0, (-(-x.shape[2 + i] // steps[i]) - 1) * steps[i] + d[i] * (w.shape[2 + i] - 1) + 1 - x.shape[2 + i]) for i in range(n)]
        first = [p // 2 if a["auto_pad"] == "SAME_UPPER" else p - p // 2 for p in all]
        model = h.make_model(h.make_graph([h.make_node("Conv", list("XWB"), ["y"], pads=first + [p - q for p, q in zip(all, first)], **{k: v for k, v in a.items() if k != "auto_pad"})], "right", [h.make_tensor_value_info(k, 1, v.shape) for k, v in given.items()], [h.make_empty_tensor_value_info("y")]), opset_imports=[h.make_opsetid("", 21)], ir_version=10)
        right = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, given); assert right[0].shape[2:] == tuple(-(-x.shape[2 + i] // steps[i]) for i in range(n))
    add("conv_" + name, "Conv", given, const=("W", "B"), domain="", rtol=1e-4, atol=1e-5, instead=right, **a)
x = normal(2, 4, 5, 6, 7)
conv("3d", x, normal(3, 4, 2, 3, 3)); conv("3d_no_bias", x, normal(3, 4, 1, 3, 2), bias=False, strides=[1, 2, 3]); conv("3d_pads", x, normal(3, 4, 3, 3, 3), pads=[1, 0, 2, 0, 1, 1], strides=[2, 1, 2]); conv("3d_dilated", x, normal(3, 4, 2, 3, 2), dilations=[2, 1, 3])
conv("3d_same_upper", x, normal(3, 4, 3, 2, 4), auto_pad="SAME_UPPER", strides=[2, 1, 3]); conv("3d_same_lower", x, normal(3, 4, 3, 2, 4), auto_pad="SAME_LOWER", strides=[2, 1, 3]); conv("3d_same_dilated", x, normal(3, 4, 3, 2, 2), auto_pad="SAME_UPPER", dilations=[2, 3, 1])
conv("3d_groups", x, normal(6, 2, 2, 3, 3), group=2, pads=[1] * 6); conv("3d_depthwise", x, normal(4, 1, 3, 3, 3), group=4, pads=[1] * 6); conv("3d_one_filter", normal(1, 1, 4, 4, 4), normal(1, 1, 4, 4, 4))
for which in ("SAME_UPPER", "SAME_LOWER"):
    conv(f"2d_dilated_{which.lower()}", normal(2, 4, 9, 11), normal(5, 4, 3, 2), auto_pad=which, dilations=[2, 3]); conv(f"2d_dilated_depthwise_{which.lower()}", normal(1, 6, 9, 11), normal(6, 1, 3, 3), auto_pad=which, dilations=[3, 2], group=6)
    conv(f"1d_dilated_{which.lower()}", normal(2, 4, 17), normal(5, 4, 4), auto_pad=which, dilations=[3], strides=[2])

with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for name, data in (("index.json", json.dumps(dict(onnxruntime=ort.__version__, cases=index), separators=(",", ":")).encode()), ("models.bin", models.getvalue()), ("values.bin", values.getvalue())):
        info = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)); info.compress_type = zipfile.ZIP_DEFLATED; z.writestr(info, data)
print(f"ONNX Runtime {ort.__version__}: {len(index)} cases with {len({o for c in index for o in c['ops']})} operators; refused {len(refused)}; loops of this file checked against it in {compared} cases")
for r in refused: print("REFUSED", r)
