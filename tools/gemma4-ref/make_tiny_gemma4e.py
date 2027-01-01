"""A tiny Gemma 4 E model (as E2B / E4B: blocks that share another block's keys and values, per-layer embeddings) and what it must compute.

  python make_tiny_gemma4e.py --out-dir <SpawnDev.ILGPU.ML.Demo/wwwroot/test-models> [--server <llama-server.exe>]

writes gemma4e-tiny.gguf (seeded random F32 weights, toy sizes, the real structure) and gemma4e-tiny.expected.json: a prompt, and the logits of every position from the
float64 reference below. With --server the reference is checked against llama.cpp first (processor only), with llama.cpp's GELU in place of the exact one: it is a table of fp16 values there.
Also gemma4e-tiny-draft.gguf, a draft model for it (gemma4-assistant), and gemma4e-tiny-draft.expected.json: three drafts in a row behind each of a few tokens of the prompt, after llama.cpp's src/models/gemma4-assistant.cpp.
7 blocks, the last 3 share: a windowed one reads block 2 and a global one block 3, the last of their kind (llama.cpp takes exactly these two places for granted). The window is shorter than the prompt.
"""
import argparse, json, os, subprocess, sys, tempfile, time, urllib.request
import numpy as np
import gguf
ap = argparse.ArgumentParser(); ap.add_argument('--out-dir', required=True); ap.add_argument('--server'); ap.add_argument('--seed', type=int, default=4); ap.add_argument('--port', type=int, default=8096)
a = ap.parse_args(); rng = np.random.default_rng(a.seed); A = 'gemma4'
VOC, D, L, SHARED, H, KV, HD, HDS, FF, P, WIN, EPS, CAP = 260, 64, 7, 3, 4, 2, 24, 16, 96, 8, 5, 1e-6, 30.0
SWA = [True, False, True, False, True, False, True]; BASE, BASES = 1e6, 1e4
hd = lambda il: HDS if SWA[il] else HD
SOURCE = [il if il < L - SHARED else max(s for s in range(L - SHARED) if SWA[s] == SWA[il]) for il in range(L)]
T = {}
def new(name, *shape, scale=None, mean=0.0): T[name] = (rng.standard_normal(shape) * (scale if scale is not None else shape[-1] ** -0.5) + mean).astype(np.float32)
new('token_embd.weight', VOC, D); new('output_norm.weight', D, scale=0.2, mean=1); new('per_layer_token_embd.weight', VOC, L * P); new('per_layer_model_proj.weight', L * P, D); new('per_layer_proj_norm.weight', P, scale=0.2, mean=1)
T['rope_freqs.weight'] = np.array([1, 1, 1, 1.5, 2, 4, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30], np.float32)      # global blocks: what each frequency is divided by; the real models turn a part of the head only
for il in range(L):
    b = f'blk.{il}.'; h = hd(il)
    new(b + 'attn_q.weight', H * h, D); new(b + 'attn_output.weight', D, H * h); new(b + 'attn_q_norm.weight', h, scale=0.2, mean=1.2)
    if SOURCE[il] == il: new(b + 'attn_k.weight', KV * h, D); new(b + 'attn_v.weight', KV * h, D); new(b + 'attn_k_norm.weight', h, scale=0.2, mean=1.2)
    for n in ('attn_norm', 'post_attention_norm', 'ffn_norm', 'post_ffw_norm', 'post_norm'): new(b + n + '.weight', D, scale=0.2, mean=1)
    new(b + 'ffn_gate.weight', FF, D); new(b + 'ffn_up.weight', FF, D); new(b + 'ffn_down.weight', D, FF); new(b + 'inp_gate.weight', P, D); new(b + 'proj.weight', D, P)
    new(b + 'layer_output_scale.weight', 1, scale=0.1, mean=0.9)

def write(path, tensors):
    w = gguf.GGUFWriter(path, A); u = lambda k, v: w.add_uint32(f'{A}.{k}', v); f = lambda k, v: w.add_float32(f'{A}.{k}', v)
    w.add_name('tiny Gemma 4 E model'); u('context_length', 256); u('embedding_length', D); u('block_count', L); u('feed_forward_length', FF); u('embedding_length_per_layer_input', P)
    u('attention.head_count', H); u('attention.head_count_kv', KV); u('attention.key_length', HD); u('attention.value_length', HD); u('attention.key_length_swa', HDS); u('attention.value_length_swa', HDS)
    u('attention.sliding_window', WIN); w.add_array(f'{A}.attention.sliding_window_pattern', SWA); u('attention.shared_kv_layers', SHARED); f('attention.layer_norm_rms_epsilon', EPS)
    f('rope.freq_base', BASE); f('rope.freq_base_swa', BASES); u('rope.dimension_count', HD); u('rope.dimension_count_swa', HDS); f('final_logit_softcapping', CAP)
    pieces = ['<pad>', '<eos>', '<bos>', '<unk>'] + [f't{i}' for i in range(VOC - 4)]
    w.add_string('tokenizer.ggml.model', 'gemma4'); w.add_array('tokenizer.ggml.merges', ['t 0']); w.add_array('tokenizer.ggml.tokens', pieces); w.add_array('tokenizer.ggml.scores', [0.0] * VOC); w.add_array('tokenizer.ggml.token_type', [3, 3, 3, 2] + [1] * (VOC - 4))
    w.add_uint32('tokenizer.ggml.bos_token_id', 2); w.add_uint32('tokenizer.ggml.eos_token_id', 1); w.add_uint32('tokenizer.ggml.unknown_token_id', 3); w.add_uint32('tokenizer.ggml.padding_token_id', 0)
    for n, t in tensors.items(): w.add_tensor(n, t)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
write(os.path.join(a.out_dir, 'gemma4e-tiny.gguf'), T)

W = {n: t.astype(np.float64) for n, t in T.items()}
rms = lambda x, weight=1.0: x / np.sqrt(np.mean(x * x, -1, keepdims=True) + EPS) * weight
gelu = lambda x: 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))      # the tanh form
half = lambda x: x.astype(np.float16).astype(np.float64)
table = lambda x: np.where(x <= -10, 0, np.where(x >= 10, x, half(gelu(half(x)))))         # llama.cpp's on the processor: fp16 in, fp16 out
def rope(x, base, by=1.0):                                                                            # [pos, heads, h]: pairs (i, i + h / 2)
    n = x.shape[-1] // 2; t = np.arange(x.shape[0])[:, None, None] * (base ** (-np.arange(n) / n) / by); c, s = np.cos(t), np.sin(t)
    return np.concatenate([x[..., :n] * c - x[..., n:] * s, x[..., n:] * c + x[..., :n] * s], -1)
def forward(ids, ple=True, gelu=gelu, W=W, state=None):
    N = len(ids); x = W['token_embd.weight'][ids] * D ** 0.5; kv = {}
    tok = W['per_layer_token_embd.weight'][ids].reshape(N, L, P) * P ** 0.5
    pro = rms((x @ W['per_layer_model_proj.weight'].T / D ** 0.5).reshape(N, L, P), W['per_layer_proj_norm.weight']); per = (pro + tok) / 2 ** 0.5
    for il in range(L):
        g = lambda n: W[f'blk.{il}.{n}.weight']; h = hd(il); turn = (BASES,) if SWA[il] else (BASE, W['rope_freqs.weight']); y = rms(x, g('attn_norm'))
        q = rope(rms((y @ g('attn_q').T).reshape(N, H, h), g('attn_q_norm')), *turn)
        if SOURCE[il] == il: kv[il] = rope(rms((y @ g('attn_k').T).reshape(N, KV, h), g('attn_k_norm')), *turn), rms((y @ g('attn_v').T).reshape(N, KV, h))
        k, v = (np.repeat(z, H // KV, 1) for z in kv[SOURCE[il]]); s = np.einsum('qhd,khd->hqk', q, k); d = np.arange(N)[:, None] - np.arange(N)
        s = np.where((d < 0) | (SWA[il] and d >= WIN), -np.inf, s); s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
        x = x + rms(np.einsum('hqk,khd->qhd', s, v).reshape(N, H * h) @ g('attn_output').T, g('post_attention_norm')); y = rms(x, g('ffn_norm'))
        x = x + rms((gelu(y @ g('ffn_gate').T) * (y @ g('ffn_up').T)) @ g('ffn_down').T, g('post_ffw_norm'))
        if ple: x = x + rms((gelu(x @ g('inp_gate').T) * per[:, il]) @ g('proj').T, g('post_norm'))
        x = x * g('layer_output_scale')
    if state is not None: state.update(kv=kv, hidden=rms(x, W['output_norm.weight']), before=x)
    return CAP * np.tanh(rms(x, W['output_norm.weight']) @ W['token_embd.weight'].T / CAP)
ids = [2] + [int(i) for i in rng.integers(4, VOC, 17)]; want = forward(ids); theirs = forward(ids, gelu=table)
logp = lambda z: z - z.max(-1, keepdims=True) - np.log(np.exp(z - z.max(-1, keepdims=True)).sum(-1, keepdims=True))
def llama(path):                                                                              # llama.cpp's log-probabilities of every position
    log = open(os.path.join(tempfile.gettempdir(), 'gemma4e-tiny.server.log'), 'w')
    p = subprocess.Popen([a.server, '-m', path, '--port', str(a.port), '--device', 'none', '-ngl', '0', '-c', '256', '-np', '1', '-t', '2', '--flash-attn', 'off', '--cache-type-k', 'f32', '--cache-type-v', 'f32', '--spec-type', 'none', '--no-warmup'],
                         stdout=log, stderr=log)
    try:
        for _ in range(120):
            if p.poll() is not None: sys.exit(f'llama-server exited, see {log.name}')
            try: urllib.request.urlopen(f'http://127.0.0.1:{a.port}/health', timeout=2); break
            except OSError: time.sleep(0.5)
        got = np.full((len(ids), VOC), np.nan)
        for n in range(1, len(ids) + 1):
            q = urllib.request.Request(f'http://127.0.0.1:{a.port}/completion', json.dumps({'prompt': ids[:n], 'n_predict': 1, 'temperature': 0, 'n_probs': VOC, 'cache_prompt': False}).encode(), {'Content-Type': 'application/json'})
            for t in json.load(urllib.request.urlopen(q, timeout=60))['completion_probabilities'][0]['top_logprobs']: got[n - 1, t['id']] = t['logprob']
        return got
    finally: p.kill(); p.wait(); log.close()
if a.server:
    # The table makes a step of every value: where single precision falls on the other side of one, llama.cpp is a little off by itself. So its parts are checked where that cannot happen: the first
    # position for all that has no attention in it, and with the gates at 0 (no GELU left) every position for keys, values, their sharing, rotation and window.
    d = np.abs(llama(os.path.join(a.out_dir, 'gemma4e-tiny.gguf')) - logp(theirs)).max(1)
    still = {n: t * 0 if n.endswith(('ffn_gate.weight', 'inp_gate.weight')) else t for n, t in T.items()}; other = os.path.join(tempfile.gettempdir(), 'gemma4e-tiny-still.gguf'); write(other, still)
    e = np.abs(llama(other) - logp(forward(ids, W={n: t.astype(np.float64) for n, t in still.items()}))).max(1); os.remove(other)
    print(f'llama.cpp, log-probabilities of all {VOC} tokens: first position {d[0]:.1e}, without the gates all {len(ids)} positions {e.max():.1e}, everything {d.max():.1e} (its table alone moves them by {np.abs(logp(theirs) - logp(want)).max():.1e})')
    if not (d[0] < 2e-5 and e.max() < 2e-5 and d.max() < 5e-3): sys.exit('the reference is not what llama.cpp computes')
print('without the per-layer embeddings the logits would differ by', f'{np.abs(forward(ids, ple=False) - want).max():.2f};', 'logits from', f'{want.min():.2f} to {want.max():.2f}')
json.dump({'tokens': ids, 'sources': SOURCE, 'logits': [[float(f'{v:.9g}') for v in row] for row in want]}, open(os.path.join(a.out_dir, 'gemma4e-tiny.expected.json'), 'w'), separators=(',', ':'))

# ---- the draft model: blocks that only have queries, over the keys and values of the model above
D2, FF2, B = 32, 80, 'gemma4-assistant'; SWA2 = [True, True, False]; T2 = T; T = {}; rng = np.random.default_rng(a.seed + 100)
new('token_embd.weight', VOC, D2); new('output_norm.weight', D2, scale=0.2, mean=1); T['rope_freqs.weight'] = T2['rope_freqs.weight']; new('nextn.pre_projection.weight', D2, 2 * D); new('nextn.post_projection.weight', D, D2)
for il, swa in enumerate(SWA2):
    b = f'blk.{il}.'; h = HDS if swa else HD
    new(b + 'attn_q.weight', H * h, D2); new(b + 'attn_output.weight', D2, H * h); new(b + 'attn_q_norm.weight', h, scale=0.2, mean=1.2); new(b + 'ffn_gate.weight', FF2, D2); new(b + 'ffn_up.weight', FF2, D2); new(b + 'ffn_down.weight', D2, FF2)
    for n in ('attn_norm', 'post_attention_norm', 'ffn_norm', 'post_ffw_norm'): new(b + n + '.weight', D2, scale=0.2, mean=1)
    new(b + 'layer_output_scale.weight', 1, scale=0.1, mean=0.9)
w = gguf.GGUFWriter(os.path.join(a.out_dir, 'gemma4e-tiny-draft.gguf'), B); u = lambda k, v: w.add_uint32(f'{B}.{k}', v); f = lambda k, v: w.add_float32(f'{B}.{k}', v)
w.add_name('tiny draft model'); u('context_length', 256); u('embedding_length', D2); u('embedding_length_out', D); u('block_count', len(SWA2)); u('nextn_predict_layers', len(SWA2)); u('feed_forward_length', FF2); u('embedding_length_per_layer_input', 0)
u('attention.head_count', H); u('attention.head_count_kv', KV); u('attention.key_length', HD); u('attention.value_length', HD); u('attention.key_length_swa', HDS); u('attention.value_length_swa', HDS); u('attention.sliding_window', WIN)
w.add_array(f'{B}.attention.sliding_window_pattern', SWA2); u('attention.shared_kv_layers', len(SWA2)); f('attention.layer_norm_rms_epsilon', EPS); f('rope.freq_base', BASE); f('rope.freq_base_swa', BASES); u('rope.dimension_count', HD); u('rope.dimension_count_swa', HDS)
w.add_string('tokenizer.ggml.model', 'gemma4'); w.add_array('tokenizer.ggml.merges', ['t 0']); w.add_array('tokenizer.ggml.tokens', ['<pad>', '<eos>', '<bos>', '<unk>'] + [f't{i}' for i in range(VOC - 4)]); w.add_array('tokenizer.ggml.token_type', [3, 3, 3, 2] + [1] * (VOC - 4))
for n, t in T.items(): w.add_tensor(n, t)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
W2 = {n: t.astype(np.float64) for n, t in T.items()}; state = {}; forward(ids, state=state)
def turned(x, at, base, by=1.0):                                                                      # one row [heads, h] at position `at`
    n = x.shape[-1] // 2; t = at * (base ** (-np.arange(n) / n) / by); return np.concatenate([x[:, :n] * np.cos(t) - x[:, n:] * np.sin(t), x[:, n:] * np.cos(t) + x[:, :n] * np.sin(t)], -1)
def draft(token, hidden, fed):
    """The token behind `token`, which is for position `fed`; the big model has run those before. Every draft of a round has this position."""
    x = W2['nextn.pre_projection.weight'] @ np.concatenate([W['token_embd.weight'][token] * D ** 0.5, hidden])
    for il, swa in enumerate(SWA2):
        g = lambda n: W2[f'blk.{il}.{n}.weight']; h = HDS if swa else HD; k, v = state['kv'][max(s for s in range(L - SHARED) if SWA[s] == swa)]
        q = turned(rms((g('attn_q') @ rms(x, g('attn_norm'))).reshape(H, h), g('attn_q_norm')), fed, *((BASES,) if swa else (BASE, W2['rope_freqs.weight'])))
        seen = np.arange(max(0, fed - WIN + 1) if swa else 0, fed); k, v = (np.repeat(z[seen], H // KV, 1) for z in (k, v)); s = np.einsum('hd,khd->hk', q, k); s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
        x = x + rms(g('attn_output') @ np.einsum('hk,khd->hd', s, v).reshape(-1), g('post_attention_norm')); y = rms(x, g('ffn_norm')); x = x + rms(g('ffn_down') @ (gelu(g('ffn_gate') @ y) * (g('ffn_up') @ y)), g('post_ffw_norm')); x = x * g('layer_output_scale')
    x = rms(x, W2['output_norm.weight']); return W2['token_embd.weight'] @ x, W2['nextn.post_projection.weight'] @ x
rounds = []
for fed in (1, 4, 9, 17):
    token, hidden, tokens, logits = ids[fed], state['hidden'][fed - 1], [], []
    for _ in range(3): row, hidden = draft(token, hidden, fed); tokens.append(int(token)); logits.append([float(f'{v:.9g}') for v in row]); token = int(row.argmax())
    rounds.append({'fed': fed, 'tokens': tokens, 'logits': logits})
one = lambda **k: np.abs(draft(ids[9], k.get('hidden', state['hidden'][8]), k.get('fed', 9))[0] - draft(ids[9], state['hidden'][8], 9)[0]).max()
print(f"draft model: from the hidden row before the final norm its logits would differ by {one(hidden=state['before'][8]):.2f}, one position earlier by {one(fed=8):.2f}")
json.dump({'tokens': ids, 'rounds': rounds}, open(os.path.join(a.out_dir, 'gemma4e-tiny-draft.expected.json'), 'w'), separators=(',', ':'))
