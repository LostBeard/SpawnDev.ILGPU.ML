"""One attention step over a chosen list of blocks (QSA), alone: what the attention kernel must give, at Qwen4's head sizes.

96 positions = 24 blocks of 4, budget 4, 16 query heads, 2 K/V heads, 256 values a head. The rows cover every tail length (0-3), a position with fewer blocks than
the budget, one exactly at it (both attend everything) and several that choose. q, k and v are int8 / 32 resp. / 64: exact in fp32, fp16 and bf16, so the K/V store's
type cannot blur the comparison. Lists are random and ascending; only the first min(budget, (p + 1) // 4) entries of a row count, the file holds -1 behind them.

  python make_qsa_attention_fixture.py --models <SpawnDev.ILGPU.ML.Demo/wwwroot/test-models>
writes qsa-attention.json (shapes, positions, lists, where each array starts) and qsa-attention.bin (q, k, v int8, then out fp32; no RoPE, no gate).
"""
import argparse, json, os
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--models', required=True); a = ap.parse_args()
r = np.random.default_rng(22); T, H, KV, D, R, B = 96, 16, 2, 256, 4, 4
pos = [9, 15, 18, 44, 61, 70, 92, 95]                                                       # p + 1 = 10 (2 blocks), 16 (4: at the budget), 19 (4 + tail 3), then 45, 62, 71, 93, 96
q8 = r.integers(-127, 128, (len(pos), H, D), dtype=np.int8); k8 = r.integers(-127, 128, (T, KV, D), dtype=np.int8); v8 = r.integers(-127, 128, (T, KV, D), dtype=np.int8)
q, k, v = q8 / 32.0, k8 / 64.0, v8 / 64.0                                                   # float64
lists = np.full((len(pos), B), -1, np.int32); out = np.zeros((len(pos), H, D)); apart = []
for i, p in enumerate(pos):
    seen = (p + 1) // R; n = min(B, seen); lists[i, :n] = np.sort(r.choice(seen, n, replace=False))
    cells = [c for b in lists[i, :n] for c in range(b * R, b * R + R)] + list(range(seen * R, p + 1))
    full = np.zeros((H, D))
    for h in range(H):
        for where, dst in ((cells, out[i]), (list(range(p + 1)), full)):
            s = k[where, h // (H // KV)] @ q[i, h] / np.sqrt(D); s = np.exp(s - s.max()); dst[h] = (s / s.sum()) @ v[where, h // (H // KV)]
    apart.append(float(np.abs(full - out[i]).max()))
print('blocks', lists.tolist()); print('tails', [(p + 1) % R for p in pos]); print('largest difference to attending everything', [round(x, 3) for x in apart])
assert {(p + 1) % R for p in pos} == {0, 1, 2, 3} and apart[:3] == [0, 0, 0] and min(apart[3:]) > 0.1
parts, at, where = [], 0, {}
for name, x in (('q', q8), ('k', k8), ('v', v8), ('out', out.astype('<f4'))):
    while at % 4: parts.append(b'\0'); at += 1
    where[name] = {'offset': at, 'shape': list(x.shape), 'type': 'f32' if name == 'out' else 'i8', 'divide_by': {'q': 32, 'k': 64, 'v': 64}.get(name, 1)}
    parts.append(x.tobytes()); at += len(parts[-1])
open(os.path.join(a.models, 'qsa-attention.bin'), 'wb').write(b''.join(parts))
json.dump({'generator': 'tools/qwen4exp-ref/make_qsa_attention_fixture.py', 'scale': 1 / np.sqrt(D), 'block': R, 'budget': B, 'positions': pos, 'lists': lists.tolist(), 'arrays': where},
          open(os.path.join(a.models, 'qsa-attention.json'), 'w', newline='\n'), indent=1)
print(at, 'bytes')
