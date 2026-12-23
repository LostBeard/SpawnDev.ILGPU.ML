"""A tiny vision tower of Qwen4's kind (mmproj GGUF, random weights, heads of 72 as in the real one) with numpy's values for a drawn picture: the fixture of Qwen3Vision_* tests.
Usage: python make_tiny_vision.py <out folder>   -> qwen3vision-tiny.gguf, qwen3vision-tiny.expected.json
"""
import sys, os, json, base64
import numpy as np, gguf
from qwen4_vision_ref import Tower, test_picture
W, H, B, F, SIDE, OUT, P = 144, 2, 2, 168, 5, 64, 16      # OUT: the width of qwen4exp-tiny*.gguf, so that one generator can have both
rng = np.random.default_rng(20261222); out = sys.argv[1]; path = os.path.join(out, 'qwen3vision-tiny.gguf')
w = gguf.GGUFWriter(path, 'clip'); w.add_name('tiny vision tower'); w.add_string('clip.projector_type', 'qwen3vl_merger'); w.add_bool('clip.has_vision_encoder', True); w.add_bool('clip.use_gelu', True)
for k, v in dict(projection_dim=OUT, image_size=SIDE * P, patch_size=P, embedding_length=W, feed_forward_length=F, block_count=B, spatial_merge_size=2).items(): w.add_uint32('clip.vision.' + k, v)
w.add_uint32('clip.vision.attention.head_count', H); w.add_float32('clip.vision.attention.layer_norm_epsilon', 1e-6); w.add_array('clip.vision.image_mean', [.5, .5, .5]); w.add_array('clip.vision.image_std', [.5, .5, .5])
w.add_array('clip.vision.is_deepstack_layers', [False] * B)
def put(name, shape, scale, half=False, around=0.0): w.add_tensor(name, (around + scale * rng.standard_normal(shape)).astype(np.float16 if half else np.float32))
def lin(name, n_out, n_in): put(name + '.weight', (n_out, n_in), .7 / np.sqrt(n_in), True); put(name + '.bias', (n_out,), .05)
def norm(name): put(name + '.weight', (W,), .1, around=1.0); put(name + '.bias', (W,), .05)
for k in ('v.patch_embd.weight', 'v.patch_embd.weight.1'): put(k, (W, 3, P, P), .6 / np.sqrt(3 * P * P), True)
put('v.patch_embd.bias', (W,), .05); put('v.position_embd.weight', (SIDE * SIDE, W), .3); norm('v.post_ln')
for b in range(B): p = f'v.blk.{b}.'; norm(p + 'ln1'); norm(p + 'ln2'); lin(p + 'attn_qkv', 3 * W, W); lin(p + 'attn_out', W, W); lin(p + 'ffn_up', F, W); lin(p + 'ffn_down', W, F)
lin('mm.0', 4 * W, 4 * W); lin('mm.2', OUT, 4 * W)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
t = Tower(path); pictures = []
for size in ((128, 96), (64, 160)):
    pic = test_picture(*size); o = t.run(pic); tanh = t.run(pic, False)['out']; print(size, o['out'].shape, 'rms', np.sqrt((o['out'] ** 2).mean()), 'the tanh merger is', abs(tanh - o['out']).max(), 'off')
    pictures.append(dict(width=size[0], height=size[1], rgb=base64.b64encode(pic.tobytes()).decode(), out=[float(f'{v:.7g}') for v in o['out'].ravel()]))
json.dump(dict(tokenWidth=OUT, pictures=pictures), open(os.path.join(out, 'qwen3vision-tiny.expected.json'), 'w')); print(os.path.getsize(path), 'bytes')
