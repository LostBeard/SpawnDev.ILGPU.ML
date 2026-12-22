"""Seeded tiny gpt-oss GGUF + the numpy reference's logits (gptoss_ref.py): the PMT fixture.

Real structure, toy sizes: n_embd 64, 2 blocks (0 windowed over 8 positions, 1 global), 4 heads of 32 (128, not n_embd, as in the
real model), 2 KV heads, attention sinks, YaRN factor 8 over 1,024 positions, 8 MXFP4 experts top 4 with biases. The same weights
twice: with llama.cpp's names (arch gpt-oss) and with Ollama's (arch gptoss, attn_sinks, attn_out, ffn_norm, no rope.scaling.type).
"apart" in the json: how far the logits move when one of those parts is left out or done another way. The generator insists that
each moves them by 0.02 or more somewhere, 100 times what the test allows.

  python make_tiny_gptoss.py --out-dir <SpawnDev.ILGPU.ML.Demo/wwwroot/test-models>
"""
import argparse, json, os, sys
import numpy as np
import gguf
from gguf import GGMLQuantizationType as Q, quants
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gptoss_ref import Model

ap = argparse.ArgumentParser(); ap.add_argument('--out-dir', required=True); ap.add_argument('--seed', type=int, default=20); a = ap.parse_args()
E, NB, H, KV, D, NE, NU, FF, VOC, WIN, T = 64, 2, 4, 2, 32, 8, 4, 32, 192, 8, 30
rng = np.random.default_rng(a.seed)
normal = lambda *shape, s=1.0: (rng.standard_normal(shape) * s).astype(np.float32)
def experts(n, k):                                       # random valid MXFP4 blocks: an exponent byte, then 16 bytes of nibbles
    b = rng.integers(0, 256, (NE, n, k // 32, 17), np.uint8); b[..., 0] = rng.integers(121, 124, b.shape[:-1]); return b.reshape(NE, n, -1)
T_ = {'token_embd.weight': (normal(VOC, E), Q.Q8_0), 'output_norm.weight': (1 + normal(E, s=.2), Q.F32), 'output.weight': (normal(VOC, E, s=.3), Q.Q8_0)}
for l in range(NB):
    p = f'blk.{l}.'
    T_[p + 'attn_norm.weight'] = (1 + normal(E, s=.2), Q.F32); T_[p + 'post_attention_norm.weight'] = (1 + normal(E, s=.2), Q.F32)
    for n, o in (('q', H * D), ('k', KV * D), ('v', KV * D)): T_[p + f'attn_{n}.weight'] = (normal(o, E, s=.12), Q.Q8_0); T_[p + f'attn_{n}.bias'] = (normal(o, s=.1), Q.F32)
    T_[p + 'attn_output.weight'] = (normal(E, H * D, s=.12), Q.Q8_0); T_[p + 'attn_output.bias'] = (normal(E, s=.1), Q.F32)
    T_[p + 'attn_sinks.weight'] = (1 + normal(H, s=.5), Q.F32)
    T_[p + 'ffn_gate_inp.weight'] = (normal(NE, E, s=.2), Q.F32); T_[p + 'ffn_gate_inp.bias'] = (normal(NE, s=.2), Q.F32)
    for n, o, i in (('gate', FF, E), ('up', FF, E), ('down', E, FF)): T_[p + f'ffn_{n}_exps.weight'] = (experts(o, i), Q.MXFP4); T_[p + f'ffn_{n}_exps.bias'] = (normal(NE, o, s=.1), Q.F32)

def write(path, arch, ollama):
    w = gguf.GGUFWriter(path, arch=arch); w.add_name(f'{arch}-tiny (synthetic test model)')
    for k, v in {'block_count': NB, 'context_length': 8192, 'embedding_length': E, 'feed_forward_length': FF, 'expert_feed_forward_length': FF, 'attention.head_count': H, 'attention.head_count_kv': KV,
                 'attention.key_length': D, 'attention.value_length': D, 'attention.sliding_window': WIN, 'expert_count': NE, 'expert_used_count': NU, 'rope.scaling.original_context_length': 1024}.items(): w.add_uint32(f'{arch}.{k}', v)
    for k, v in {'attention.layer_norm_rms_epsilon': 1e-5, 'rope.freq_base': 1000.0, 'rope.scaling.factor': 8.0}.items(): w.add_float32(f'{arch}.{k}', v)
    if not ollama:
        w.add_string(f'{arch}.rope.scaling.type', 'yarn'); w.add_float32(f'{arch}.rope.scaling.yarn_beta_fast', 32.0); w.add_float32(f'{arch}.rope.scaling.yarn_beta_slow', 1.0)
    w.add_tokenizer_model('gpt2'); w.add_token_list([f't{i}' for i in range(VOC)]); w.add_token_types([1] * VOC); w.add_token_merges(['t 0'])
    for n, (v, q) in T_.items():
        if ollama: n = n.replace('attn_sinks.weight', 'attn_sinks').replace('attn_output.', 'attn_out.').replace('post_attention_norm', 'ffn_norm')
        if q == Q.F32: w.add_tensor(n, v)
        else: w.add_tensor(n, v if q == Q.MXFP4 else quants.quantize(v, q), raw_dtype=q)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
one, two = (os.path.join(a.out_dir, n) for n in ('gptoss-tiny.gguf', 'gptoss-tiny-ollama.gguf'))
write(one, 'gpt-oss', False); write(two, 'gptoss', True)

m = Model(one); ids = [int(x) for x in rng.integers(0, VOC, T)]; full = m.logits(ids)
assert np.array_equal(full, Model(two).logits(ids)), 'the two files differ'
apart = {n: float(np.abs(m.logits(ids, **k) - full).max()) for n, k in {'no YaRN': dict(yarn=False), 'YaRN with a rounded range': dict(truncate=True), 'YaRN without its magnitude': dict(magnitude=False),
         'no attention sinks': dict(sinks=False), 'every block global': dict(windows=False), 'every block windowed': dict(period=1)}.items()}
print({k: round(v, 3) for k, v in apart.items()}, 'largest logit %.2f' % np.abs(full).max()); assert min(apart.values()) > 0.02
top = np.sort(full, -1)
json.dump({'tokens': ids, 'window': WIN, 'apart': {k: round(v, 4) for k, v in apart.items()}, 'top1_margin': [round(float(x), 4) for x in top[:, -1] - top[:, -2]],
           'logits': [[float('%.7g' % x) for x in r] for r in full]}, open(os.path.join(a.out_dir, 'gptoss-tiny.expected.json'), 'w'), separators=(',', ':'))
print({n: os.path.getsize(os.path.join(a.out_dir, n)) for n in ('gptoss-tiny.gguf', 'gptoss-tiny-ollama.gguf', 'gptoss-tiny.expected.json')})
