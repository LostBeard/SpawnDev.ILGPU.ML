"""Small models that make a vector of a text (or judge a pair of texts), with random weights, and what comes out of them.

  python make_embedding_models.py --server <llama-server> --out <gguf-embeddings.json> [--only name;name] [--keep <dir>]

As make_kind_models.py, whose form of a model this uses. The expected values come from the numpy model below, in float64. llama.cpp is the witness: with its GELU (the tanh form, from a table in half precision) the numpy model has to give
llama.cpp's own vectors. The fixture then has the values with the GELU that the models were trained with: the exact one in BERT's kinds, the tanh form in Gemma's. Rules: src/models/{bert,nomic-bert,gemma-embedding,gemma-embedding2,eurobert,
qwen3}.cpp and build_pooling of llama.cpp (MIT). Which text of a pair a token belongs to (BERT's second row of token_types) is the original's rule; llama.cpp takes the first row for all.
"""
import argparse, json, math, os, subprocess, sys, tempfile, time, urllib.request
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_kind_models import Model, values, write, EMBD, HEADS, HEAD, FF, VOCAB, WINDOW, SHORT, LONG
FIRST = 201        # the number of the first case: the weights come from it


# ---- the models ----
class Embedder(Model):
    def __init__(self, name, kind, pooling=None, **keys):
        super().__init__(name, kind, **keys); self.pooling = pooling; self.meta['tokenizer.ggml.add_space_prefix'] = False       # the vocabulary has no space, and llama.cpp reads a reranker's texts itself
        if pooling is not None: self.key('pooling_type', pooling)

    def bert(self, types=2, joined=False, gate=False, bias=True, eps=1e-12, turned=False, experts=None):
        self.drop('attention.head_count_kv', 'attention.key_length', 'attention.value_length', 'rope.dimension_count', 'attention.layer_norm_rms_epsilon'); self.key('attention.causal', False); self.key('attention.layer_norm_epsilon', eps)
        turned = turned or gate
        if not turned: self.drop('rope.freq_base')
        if experts: self.key('expert_count', experts[0]); self.key('expert_used_count', experts[1]); self.key('moe_every_n_layers', 2)
        self.meta['tokenizer.ggml.token_type_count'] = types; self.tensors = [t for t in self.tensors if t[0] != 'output_norm.weight']
        self.add('token_types.weight', [self.embd, types] if types > 1 else [self.embd], 0, 1)
        if not turned: self.add('position_embd.weight', [self.embd, 64], 0, 1); self.key('context_length', 64)
        self.layer_norm('token_embd_norm')
        for l in range(self.layers):
            b = f'blk.{l}.'; q = self.embd
            if joined: self.linear(b + 'attn_qkv', q, 3 * q, 1.5, bias)
            else:
                for c in 'qkv': self.linear(b + 'attn_' + c, q, q, 1.5, bias)
            self.linear(b + 'attn_output', q, q, 1.2, bias); self.layer_norm(b + 'attn_output_norm')
            if experts and l % 2 == 1:
                self.linear(b + 'ffn_gate_inp', q, experts[0], 3)
                for n, x, y in (('up', q, self.ff), ('down', self.ff, q)): self.add(b + f'ffn_{n}_exps.weight', [x, y, experts[0]], 0, 1.5 * math.sqrt(12 / x))
            else: self.gated(b, bias, gate=gate)
            self.layer_norm(b + 'layer_output_norm')
        return self

    # BERT's blocks without a table of places: every head's scores fall with the distance by a slope of its own. 'one': the gate in one matrix with what it is multiplied by, queries and keys normed, and a second norm behind the attention
    def jina(self, one=False):
        self.bert(bias=True); self.drop('context_length'); self.key('context_length', 256); self.tensors = [t for t in self.tensors if t[0] != 'position_embd.weight']
        for l in range(self.layers):
            b = f'blk.{l}.'
            if one:
                next(t for t in self.tensors if t[0] == b + 'ffn_up.weight')[1][1] *= 2; next(t for t in self.tensors if t[0] == b + 'ffn_up.bias')[1][0] *= 2
                for n in ('attn_q_norm', 'attn_k_norm', 'attn_norm_2'): self.layer_norm(b + n)
            else: self.linear(b + 'ffn_gate', self.embd, self.ff); self.tensors = [t for t in self.tensors if t[0] != b + 'ffn_up.bias']
        return self

    def layer_norm(self, name): self.norm(name); return self.add(name + '.bias', [self.embd], 0, .6)

    def judge(self, dense=True, labels=1):
        if dense: self.linear('cls', self.embd, self.embd, 1.5, True)
        self.linear('cls.output', self.embd, labels, 1.5, True)
        if labels > 1: self.key('classifier.output_labels', [f'label {i}' for i in range(labels)])
        return self

    def gemma(self, dense=None):
        self.drop('vocab_size')
        for l in range(self.layers):
            b = f'blk.{l}.'; self.norm(b + 'attn_norm'); self.attention(b, qk='head'); self.norm(b + 'post_attention_norm'); self.norm(b + 'ffn_norm'); self.gated(b); self.norm(b + 'post_ffw_norm')
        if dense: self.linear('dense_2', self.embd, dense); self.linear('dense_3', dense, self.embd); self.key('dense_2_feat_in', self.embd); self.key('dense_2_feat_out', dense); self.key('dense_3_feat_in', dense); self.key('dense_3_feat_out', self.embd)
        return self

    # other heads in the blocks that see everything, a second input for each block made of the embedding, and a matrix behind the last norm
    def gemma2(self, full=(2, 5), per=24, out=80):
        self.drop('vocab_size'); self.key('attention.causal', False); self.key('embedding_length_per_layer_input', per); self.key('embedding_length_out', out); self.key('attention.key_length', 2 * HEAD); self.key('attention.value_length', 2 * HEAD)
        self.key('attention.key_length_swa', HEAD); self.key('attention.value_length_swa', HEAD); self.key('rope.dimension_count', 2 * HEAD); self.key('rope.dimension_count_swa', HEAD); self.key('attention.shared_kv_layers', 0)
        kv = [1 if l in full else 2 for l in range(self.layers)]; self.key('attention.head_count_kv', kv); self.key('attention.sliding_window_pattern', [l not in full for l in range(self.layers)])
        self.linear('per_layer_model_proj', self.embd, per * self.layers); self.norm('per_layer_proj_norm', per); self.linear('output', self.embd, out)
        for l in range(self.layers):
            b = f'blk.{l}.'; self.head_width, self.kv = (2 * HEAD if l in full else HEAD), kv[l]; wide = self.head_width; q, k = self.heads * wide, self.kv * wide; self.norm(b + 'attn_norm')
            self.linear(b + 'attn_q', self.embd, q); self.linear(b + 'attn_k', self.embd, k); self.linear(b + 'attn_v', self.embd, k); self.linear(b + 'attn_output', q, self.embd, 1.2); self.norm(b + 'attn_q_norm', wide); self.norm(b + 'attn_k_norm', wide)
            self.norm(b + 'post_attention_norm'); self.norm(b + 'ffn_norm'); self.gated(b); self.norm(b + 'post_ffw_norm'); self.linear(b + 'inp_gate', self.embd, per); self.linear(b + 'proj', per, self.embd); self.norm(b + 'post_norm')
            self.add(b + 'layer_output_scale.weight', [1], .8, .4)
        return self

    def llama(self, qk=None, bias=False):
        for l in range(self.layers): b = f'blk.{l}.'; self.norm(b + 'attn_norm'); self.attention(b, qk=qk, bias=bias); self.norm(b + 'ffn_norm'); self.gated(b)
        return self


BERT = dict(kv=HEADS, embedding=1.0)
CASES = [
    lambda: Embedder('bert, first row', 'bert', 2, **BERT).bert(),
    lambda: Embedder('bert, mean, one row of types, one matrix for the heads', 'bert', 1, **BERT).bert(types=1, joined=True, eps=1e-5),
    lambda: Embedder('bert, a reranker that does not say so', 'bert', layers=3, **BERT).bert(types=1, eps=1e-5).judge(),
    lambda: Embedder('bert, three labels without a layer before them', 'bert', 4, layers=3, **BERT).bert().judge(dense=False, labels=3),
    lambda: Embedder('nomic-bert', 'nomic-bert', 1, rope__freq_base=1000.0, **BERT).bert(gate=True, bias=False),
    lambda: Embedder('gemma-embedding', 'gemma-embedding', 1, layers=7, embedding=.4, attention__sliding_window=WINDOW, rope__freq_base=1000000.0, rope__freq_base_swa=10000.0).gemma(dense=128),
    lambda: Embedder('gemma-embedding, every third block sees everything, an odd window', 'gemma-embedding', 1, embedding=.4, kv=1, attention__sliding_window=9, attention__sliding_window_pattern=3, rope__freq_base=1000000.0, rope__freq_base_swa=5000.0).gemma(),
    lambda: Embedder('gemma-embedding2', 'gemma-embedding2', 1, layers=6, embedding=.4, attention__sliding_window=WINDOW, rope__freq_base=1000000.0, rope__freq_base_swa=10000.0).gemma2(),
    lambda: Embedder('eurobert, last row', 'eurobert', 3, kv=HEADS, rope__freq_base=250000.0, attention__causal=False).llama(),
    lambda: Embedder('qwen3, last row', 'qwen3', 3, rope__freq_base=1000000.0).llama(qk='head'),
    lambda: Embedder('qwen3, a reranker', 'qwen3', 4, classifier__output_labels=['yes', 'no']).llama(qk='head').linear('cls.output', EMBD, 2),
    lambda: Embedder('qwen2, mean of a model that writes text', 'qwen2', None, tied=False).llama(bias=True),
    lambda: Embedder('nomic-bert-moe', 'nomic-bert-moe', 1, **BERT).bert(types=1, joined=True, eps=1e-5, turned=True, experts=(6, 2)),
    lambda: Embedder('jina-bert-v2', 'jina-bert-v2', 1, **BERT).jina(),
    lambda: Embedder('jina-bert-v2, six heads, one matrix for gate and up, two norms behind the attention', 'jina-bert-v2', 2, embd=96, heads=6, kv=6, embedding=1.0).jina(one=True),
    lambda: Embedder('jina-bert-v2, a reranker with one layer', 'jina-bert-v2', layers=3, **BERT).jina().linear('cls', EMBD, 1, 1.5, True),
]
GIVEN = {'qwen2, mean of a model that writes text': 1}        # the pooling, where the file says none


# ---- the same in numpy ----
def tanh_gelu(x): return .5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + .044715 * x ** 3)))
def table_gelu(x): half = x.astype(np.float16).astype(np.float64); return np.where(x <= -10, 0, np.where(x >= 10, x, tanh_gelu(half).astype(np.float16).astype(np.float64)))        # ggml: GGML_GELU_FP16
def exact_gelu(x): return .5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
def silu(x): return x / (1 + np.exp(-x))
def rms(x, eps): return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps)
def centered(x, eps): x = x - x.mean(-1, keepdims=True); return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps)
def softmax(x): x = np.exp(x - x.max(-1, keepdims=True)); return x / x.sum(-1, keepdims=True)


def turn(x, base):        # [n, heads, width], halves of a head paired
    n, _, w = x.shape; angle = np.arange(n)[:, None, None] * base ** (-np.arange(0, w, 2) / w); a, b = x[..., :w // 2], x[..., w // 2:]; return np.concatenate([a * np.cos(angle) - b * np.sin(angle), a * np.sin(angle) + b * np.cos(angle)], -1)


def vector(case, m, ids, parts, gelu, plain, moved=None):
    """The model's result for the tokens. gelu: of a gate in Gemma's kinds; plain: of the feed-forward and the classifier in BERT's. moved: random numbers that move each weight as much as float32 rounds."""
    T = {name: values(case, i, math.prod(ne), center, spread).astype(np.float64).reshape(ne[::-1]) for i, (name, ne, center, spread) in enumerate(m.tensors)}
    if moved: T = {name: t * (1 + 2 ** -24 * moved.standard_normal(t.shape)) for name, t in T.items()}
    key = lambda k, d=None: m.meta.get(f'{m.kind}.{k}', d); n = len(ids); L = m.layers; jina = m.kind == 'jina-bert-v2'; bert = jina or m.kind in ('bert', 'nomic-bert', 'nomic-bert-moe'); gemma = m.kind.startswith('gemma'); second = m.kind == 'gemma-embedding2'
    lin = lambda name, x: x @ T[name + '.weight'].T + T.get(name + '.bias', 0)
    ln = lambda name, x: centered(x, key('attention.layer_norm_epsilon')) * T[name + '.weight'] + T[name + '.bias']
    rn = lambda name, x: rms(x, key('attention.layer_norm_rms_epsilon')) * T[name + '.weight']
    x = T['token_embd.weight'][ids]
    if bert:
        types = T['token_types.weight']; x = x + (types if types.ndim == 1 else types[parts])
        if 'position_embd.weight' in T: x = x + T['position_embd.weight'][:n]
        x = ln('token_embd_norm', x)
    if gemma: x = x * math.sqrt(m.embd)
    if second: per = rn('per_layer_proj_norm', (lin('per_layer_model_proj', x) / math.sqrt(m.embd)).reshape(n, L, -1))
    causal = not (bert or gemma or m.kind == 'eurobert'); away = np.arange(n)[None] - np.arange(n)[:, None]        # key - query

    def attention(b, x, full):
        if b + 'attn_qkv.weight' in T: q, k, v = np.split(lin(b + 'attn_qkv', x), 3, -1)
        else: q, k, v = (lin(b + 'attn_' + c, x) for c in 'qkv')
        if bert and b + 'attn_q_norm.weight' in T: q, k = ln(b + 'attn_q_norm', q), ln(b + 'attn_k_norm', k)
        wide = q.shape[-1] // m.heads; q, k, v = (z.reshape(n, -1, wide) for z in (q, k, v))
        if not bert and b + 'attn_q_norm.weight' in T: q, k = rn(b + 'attn_q_norm', q), rn(b + 'attn_k_norm', k)
        if second: v = rms(v, key('attention.layer_norm_rms_epsilon'))
        if m.kind not in ('bert', 'jina-bert-v2'): base = key('rope.freq_base') if full else key('rope.freq_base_swa'); q, k = turn(q, base), turn(k, base)
        k, v = (np.repeat(z, m.heads // z.shape[1], 1) for z in (k, v)); s = np.einsum('qhd,khd->hqk', q, k) * (1 if second else 1 / math.sqrt(wide))
        if causal: s = np.where(away[None] > 0, -np.inf, s)
        if jina:
            low = 2 ** int(math.log2(m.heads)); slope = [2 ** (-8 * (h + 1) / low) if h < low else 2 ** (-4 * (2 * (h - low) + 1) / low) for h in range(m.heads)]; s = s - np.array(slope)[:, None, None] * np.abs(away)[None]
        if not full: s = np.where(np.abs(away)[None] > key('attention.sliding_window') // 2, -np.inf, s)
        return lin(b + 'attn_output', np.einsum('hqk,khd->qhd', softmax(s), v).reshape(n, -1))

    pattern = key('attention.sliding_window_pattern', 6)
    for l in range(L):
        b = f'blk.{l}.'; full = not gemma or (not pattern[l] if isinstance(pattern, list) else l % pattern == pattern - 1)
        if bert:
            read = x; x = ln(b + 'attn_output_norm', x + attention(b, x, True))
            if b + 'attn_norm_2.weight' in T: x = ln(b + 'attn_norm_2', x + read)
            if b + 'ffn_up_exps.weight' in T:       # no gate; the share of all experts is the weight of the chosen ones
                share = softmax(lin(b + 'ffn_gate_inp', x)); f = np.zeros_like(x)
                for r in range(n):
                    for e in np.argsort(-share[r])[:key('expert_used_count')]: f[r] += share[r, e] * (T[b + 'ffn_down_exps.weight'][e] @ plain(T[b + 'ffn_up_exps.weight'][e] @ x[r]))
                x = ln(b + 'layer_output_norm', x + f); continue
            up = lin(b + 'ffn_up', x); act = plain if jina else silu
            if up.shape[-1] == 2 * m.ff: gate, up = np.split(up, 2, -1); f = act(gate) * up
            else: f = act(lin(b + 'ffn_gate', x)) * up if b + 'ffn_gate.weight' in T else plain(up)
            x = ln(b + 'layer_output_norm', x + lin(b + 'ffn_down', f)); continue
        a = attention(b, rn(b + 'attn_norm', x), full); x = x + (rn(b + 'post_attention_norm', a) if gemma else a); h = rn(b + 'ffn_norm', x)
        f = lin(b + 'ffn_down', (gelu if gemma else silu)(lin(b + 'ffn_gate', h)) * lin(b + 'ffn_up', h)); x = x + (rn(b + 'post_ffw_norm', f) if gemma else f)
        if second: x = (x + rn(b + 'post_norm', lin(b + 'proj', gelu(lin(b + 'inp_gate', x)) * per[:, l]))) * T[b + 'layer_output_scale.weight']
    if not bert: x = rn('output_norm', x)

    pooling = m.pooling if m.pooling is not None else GIVEN.get(m.name, 4); x = x.mean(0) if pooling == 1 else x[-1] if pooling == 3 or pooling == 4 and m.kind == 'qwen3' else x[0]
    if pooling == 4:
        if 'cls.weight' in T: x = np.tanh(lin('cls', x))
        if 'cls.output.weight' in T: x = lin('cls.output', x)
        return softmax(x) if m.kind == 'qwen3' else x
    if 'dense_2.weight' in T: x = lin('dense_3', lin('dense_2', x))
    if second: x = lin('output', x)
    return x


# ---- llama.cpp ----
def llama(server, path, port, m):
    pooling = m.pooling if m.pooling is not None else GIVEN.get(m.name, 4); log = open(path + '.log', 'w')
    args = [server, '-m', path, '--port', str(port), '--device', 'none', '-ngl', '0', '-c', '64', '-b', '64', '-ub', '64', '-np', '1', '-t', '1', '-tb', '1', '-ctk', 'f32', '-ctv', 'f32', '-fa', 'off', '--no-warmup', '--no-webui', '--embd-normalize', '-1', '--embedding', '--pooling', ('none', 'mean', 'cls', 'last', 'rank')[pooling]]
    if pooling == 4: args.append('--reranking')
    p = subprocess.Popen(args, stdout=log, stderr=log)
    try:
        for _ in range(200):
            if p.poll() is not None: raise RuntimeError(open(path + '.log', errors='replace').read()[-900:])
            try: urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2); break
            except OSError: time.sleep(.1)
        def ask(ids):
            r = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/embedding', json.dumps({'content': ids, 'embd_normalize': -1}).encode(), {'Content-Type': 'application/json'}), timeout=60)); e = r[0]['embedding']; return np.array(e[0] if isinstance(e[0], list) else e)
        if pooling != 4: return [(x, ask(x)) for x in (SHORT, LONG)]
        # a reranker takes texts, and its endpoint gives the first value: the tokens as the server puts them together (format_prompt_rerank)
        post = lambda path, body: json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=60)); rows = []
        for ids in (SHORT, LONG):
            words = [''.join(chr(0x4e00 + i - 3) for i in part) for part in (ids[:4], ids[4:])]; tokens = [1] + sum((post('tokenize', {'content': w, 'add_special': False})['tokens'] for w in words), [])
            rows.append((tokens, np.array([post('rerank', {'query': words[0], 'documents': [words[1]]})['results'][0]['relevance_score']])))
        return rows
    finally: p.kill(); p.wait(); log.close()


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--server', required=True); a.add_argument('--out', required=True); a.add_argument('--only'); a.add_argument('--keep'); a.add_argument('--port', type=int, default=9111); a = a.parse_args()
    folder = a.keep or tempfile.mkdtemp(); os.makedirs(folder, exist_ok=True); made, wrong = [], []
    for case, make in enumerate(CASES, FIRST):
        m = make()
        if a.only and m.name not in a.only.split(';'): continue
        path = os.path.join(folder, f'embedding-{case}.gguf'); write(path, case, m); far = '?'; apart = lambda x, y: float(np.abs(x - y).max() / np.abs(y).max())
        # how far float32's rounding moves the result; more with the table, whose entries are steps
        def noise(*gelus, ids=LONG, tries=6): none = np.zeros(len(ids), int); best = vector(case, m, ids, none, *gelus); return max(apart(vector(case, m, ids, none, *gelus, np.random.default_rng(i)), best) for i in range(tries))
        rounding, steps = noise(tanh_gelu, exact_gelu), noise(table_gelu, table_gelu)
        try:
            asked = llama(a.server, path, a.port + case, m); pairs = [(t, vector(case, m, x, np.zeros(len(x), int), table_gelu, table_gelu)) for x, t in asked]; steps = max([steps] + [noise(table_gelu, table_gelu, ids=x, tries=30) for x, _ in asked]); far = [apart(t, o[:len(t)]) for t, o in pairs]
            if max(far) > max(3e-6, 4 * steps): wrong.append(m.name)
        except Exception as e: wrong.append(m.name); far = (str(e) + (e.read().decode() if hasattr(e, 'read') else ''))[-700:]
        runs = []
        for ids, parts in ((SHORT, None), (LONG, None), (LONG[:12], [0] * 5 + [1] * 7)):
            if parts and m.meta.get('tokenizer.ggml.token_type_count') != 2: continue
            if parts and m.kind == 'nomic-bert': continue
            v = vector(case, m, ids, np.array(parts or [0] * len(ids)), tanh_gelu, exact_gelu); runs.append({'ids': ids, **({'parts': parts} if parts else {}), 'values': [float(f'{x:.7g}') for x in v]})
        form = [vector(case, m, LONG, np.zeros(len(LONG), int), tanh_gelu, g) for g in (tanh_gelu, exact_gelu)]
        print(f"{m.name}: {len(runs[0]['values'])} values, llama.cpp and numpy apart by {far} of the largest, rounding moves them by {rounding:.1e}, with the table by {steps:.1e}; the exact GELU in place of the tanh form moves them by {np.abs(form[0] - form[1]).max() / np.abs(form[1]).max():.1e}")
        made.append({'case': case, 'name': m.name, 'kind': m.kind, 'pooling': GIVEN.get(m.name), 'rounding': float(f'{rounding:.2g}'), 'meta': m.meta, 'tensors': m.tensors, 'runs': runs})
        if not a.keep: os.remove(path)
    json.dump({'made_by': 'tools/gguf-kinds/make_embedding_models.py', 'vocab': VOCAB, 'cases': made}, open(a.out, 'w', newline='\n'), separators=(',', ':'))
    print(f'{len(made)} models, not as llama.cpp: {wrong}; {os.path.getsize(a.out)} bytes')
