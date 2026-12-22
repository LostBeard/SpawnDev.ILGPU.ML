"""The sparse attention (QSA) on the tiny model: expected values with a budget small enough to need it, checked against llama.cpp.

qwen4exp-tiny.gguf keeps 512 blocks (attention.indexer.top_k 2048), so 12 tokens never drop one. Here the same file runs with top_k 8 = two blocks of four:
from the 12th token on a position chooses. Nothing but that number changes, so the tests patch it in the header instead of loading a second model.

  python make_qsa_fixture.py --models <SpawnDev.ILGPU.ML.Demo/wwwroot/test-models> [--server <llama-server.exe>]
writes qwen4exp-tiny-qsa.expected.json: tokens, the logits of every position, and for each position the kept blocks (ascending). With --server llama.cpp
runs the patched file on every prompt length from 11 tokens on and its top 20 log-probabilities are compared (it quantizes activations: about 0.003 off).
"""
import argparse, gc, json, os, struct, subprocess, sys, tempfile, time, urllib.request
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen4exp_ref as R

ap = argparse.ArgumentParser(); ap.add_argument('--models', required=True); ap.add_argument('--server'); ap.add_argument('--port', type=int, default=8097)
ap.add_argument('--top-k', type=int, default=8); ap.add_argument('--n', type=int, default=30)
a = ap.parse_args()
raw = bytearray(open(os.path.join(a.models, 'qwen4exp-tiny.gguf'), 'rb').read())
key = b'qwen4exp.attention.indexer.top_k'; at = raw.index(key) + len(key)
assert struct.unpack_from('<II', raw, at) == (4, 2048); struct.pack_into('<I', raw, at + 4, a.top_k)
tmp = os.path.join(tempfile.mkdtemp(prefix='qsa'), 'tiny-qsa.gguf'); open(tmp, 'wb').write(raw)

first = [17, 301, 45, 9, 3, 120, 121, 7, 500, 64, 64, 233]                                  # the prompt of qwen4exp-tiny.expected.json, then seeded ones
tokens = first + [int(t) for t in np.random.default_rng(11).integers(4, 512, a.n - len(first))]
ref = R.Ref(R.Model(tmp)); ref.want_all = True; ref.forward(tokens)
logits = ref.all_logits.astype(np.float32); (il, keep), = ref.kept.items()
blocks = [[int(b) for b in np.flatnonzero(row)] for row in keep]
os.environ['QWEN4_REF_DENSE'] = '1'; dense = R.Ref(R.Model(tmp)); dense.want_all = True; dense.forward(tokens)
apart = np.abs(dense.all_logits - logits).max(1)
print('kept blocks', blocks); print('largest logit difference to attending everything, per position:', ' '.join(f'{v:.3f}' for v in apart))
assert all(v == 0 for v in apart[:11]) and all(v > 0.01 for v in apart[11:] if v != 0) and (apart[11:] > 0.01).sum() > 10, 'the selection does not show in the logits'
if a.server:
    p = subprocess.Popen([a.server, '-m', tmp, '--port', str(a.port), '--device', 'none', '-ngl', '0', '-c', '256', '-np', '1', '-t', '4', '--flash-attn', 'off', '--spec-type', 'none',
                          '--no-mmproj-auto', '--no-warmup'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    def post(path, body): return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{a.port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=60))
    try:
        while True:
            if p.poll() is not None: raise SystemExit('llama-server exited')
            try: urllib.request.urlopen(f'http://127.0.0.1:{a.port}/health', timeout=2); break
            except OSError: time.sleep(0.5)
        def lp(row): row = row.astype(np.float64); return row - row.max() - np.log(np.exp(row - row.max()).sum())
        for n in range(11, len(tokens) + 1):
            top = post('/completion', {'prompt': tokens[:n], 'n_predict': 1, 'n_probs': 20, 'temperature': 0, 'cache_prompt': False})['completion_probabilities'][0]['top_logprobs']
            s, d = lp(logits[n - 1]), lp(dense.all_logits[n - 1])
            print(f'{n} tokens: llama.cpp differs by {max(abs(s[t["id"]] - t["logprob"]) for t in top):.4f} from the selection, {max(abs(d[t["id"]] - t["logprob"]) for t in top):.4f} from attending everything')
    finally: p.terminate(); p.wait()
del ref, dense; gc.collect()                                                                  # Windows: the reference maps the file
os.remove(tmp); os.rmdir(os.path.dirname(tmp))
srt = np.sort(logits, axis=1)
exp = {'model': 'qwen4exp-tiny.gguf with attention.indexer.top_k = %d' % a.top_k, 'generator': 'tools/qwen4exp-ref/make_qsa_fixture.py', 'top_k': a.top_k, 'tokens': tokens, 'blocks': blocks,
       'logits': [[round(float(v), 6) for v in row] for row in logits], 'top1_margin': [float(v) for v in (srt[:, -1] - srt[:, -2])]}
jp = os.path.join(a.models, 'qwen4exp-tiny-qsa.expected.json'); json.dump(exp, open(jp, 'w', newline='\n'), separators=(',', ':')); print(jp, os.path.getsize(jp), 'bytes')
