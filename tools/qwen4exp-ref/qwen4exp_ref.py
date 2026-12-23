"""Numpy reference forward for Qwen4 (GGUF arch "qwen4exp"), text only, one prefill pass.

Written from llama.cpp's src/models/qwen4exp.cpp (MIT) and the GGUF metadata. It is the per-layer oracle
for the SpawnDev.ILGPU.ML port: every stage can be dumped (--dump DIR) as raw little-endian f32.

Dense attention is exact while the context holds no more than indexer.top_k / compress_ratio complete
blocks (llama.cpp's "all-fit" path), about 2048 tokens for Qwen4-35B-A3B. The QSA indexer, the MTP block
and vision are not modelled.

--trace FILE saves the routed expert ids (expert-cache studies).

Usage (gguf-py from a llama.cpp tree that knows IQ4_NL must be importable):
  python qwen4exp_ref.py --gguf <...-00001-of-00002.gguf> --tokens 1,2,3 [--top 20] [--dump DIR] [--layers N]
Weights are memory-mapped and dequantized per use; only the selected experts are decoded.
"""
import argparse, os, struct, sys, json
import numpy as np

# ───────────────────────────── GGUF reading ─────────────────────────────
_T = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}

class GGUFFile:
    def __init__(self, path, keep_arrays_over=64):
        self.path = path
        self.meta = {}
        self.tensors = {}
        with open(path, 'rb') as f:
            def rd(fmt):
                return struct.unpack('<' + fmt, f.read(struct.calcsize(fmt)))[0]
            def rstr():
                return f.read(rd('Q')).decode('utf-8', 'replace')
            def rval(t, key):
                if t in _T: return rd(_T[t])
                if t == 8: return rstr()
                et = rd('I'); n = rd('Q')
                if et in _T and n > keep_arrays_over:
                    return np.frombuffer(f.read(n * struct.calcsize(_T[et])), dtype='<' + _T[et].replace('?', 'b1') if et != 7 else '?')
                if et == 8 and n > keep_arrays_over and not key.endswith('.tokens'):
                    for _ in range(n): f.seek(rd('Q'), 1)
                    return None
                return [rval(et, key) for _ in range(n)]
            assert f.read(4) == b'GGUF'
            rd('I'); nt = rd('Q'); nk = rd('Q')
            for _ in range(nk):
                k = rstr(); t = rd('I'); self.meta[k] = rval(t, k)
            infos = []
            for _ in range(nt):
                name = rstr(); nd = rd('I'); dims = [rd('Q') for _ in range(nd)]; tt = rd('I'); off = rd('Q')
                infos.append((name, dims, tt, off))
            align = self.meta.get('general.alignment', 32)
            base = (f.tell() + align - 1) // align * align
        self.mm = np.memmap(path, dtype=np.uint8, mode='r')
        for name, dims, tt, off in infos:
            self.tensors[name] = (dims, tt, base + off)

class Model:
    def __init__(self, first):
        import gguf
        from gguf import quants
        self.quants = quants; self.gguf = gguf
        self.files = [GGUFFile(first)]
        n = self.files[0].meta.get('split.count', 1)
        for i in range(1, n):
            self.files.append(GGUFFile(first.replace('-00001-of-', f'-{i + 1:05d}-of-')))
        self.meta = self.files[0].meta
        self.arch = self.meta['general.architecture']
        self.index = {}
        for f in self.files:
            for k, v in f.tensors.items(): self.index[k] = (f, *v)

    def m(self, key, default=None):
        return self.meta.get(f'{self.arch}.{key}', default)

    def has(self, name): return name in self.index

    def _sizes(self, tt):
        qt = self.gguf.GGMLQuantizationType(tt)
        blk, tsz = self.gguf.GGML_QUANT_SIZES[qt]
        return qt, blk, tsz

    def rows(self, name, row_idx):
        """Dequantize the given rows (index over every dim but ne[0]) -> [len(rows), ne0] f32."""
        f, dims, tt, off = self.index[name]
        qt, blk, tsz = self._sizes(tt)
        ne0 = dims[0]; rb = ne0 // blk * tsz
        row_idx = np.asarray(row_idx, dtype=np.int64)
        raw = np.stack([np.asarray(f.mm[off + r * rb: off + (r + 1) * rb]) for r in row_idx])
        return self._deq(raw, qt, ne0)

    def _deq(self, raw, qt, ne0):
        G = self.gguf.GGMLQuantizationType
        if qt == G.F32: return raw.view('<f4').reshape(raw.shape[0], ne0).astype(np.float32)
        if qt == G.F16: return raw.view('<f2').reshape(raw.shape[0], ne0).astype(np.float32)
        return np.ascontiguousarray(self.quants.dequantize(raw, qt), dtype=np.float32).reshape(raw.shape[0], ne0)

    def w(self, name, row_range=None):
        """Whole tensor as numpy [..., ne1, ne0] f32 (2D weight: [n_out, n_in]); row_range over the flattened rows."""
        f, dims, tt, off = self.index[name]
        qt, blk, tsz = self._sizes(tt)
        ne0 = dims[0]; rb = ne0 // blk * tsz
        nrows = int(np.prod(dims[1:])) if len(dims) > 1 else 1
        a, b = (0, nrows) if row_range is None else row_range
        raw = np.asarray(f.mm[off + a * rb: off + b * rb]).reshape(b - a, rb)
        out = self._deq(raw, qt, ne0)
        if row_range is None: out = out.reshape(list(reversed(dims)))
        return out

# ───────────────────────────── math helpers ─────────────────────────────
def sigmoid(x): return (1.0 / (1.0 + np.exp(-x.astype(np.float64)))).astype(np.float32)
def silu(x): return x * sigmoid(x)
def softplus(x): return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20)))).astype(np.float32)
def rms(x, eps): return x / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + eps).astype(np.float32)

def act_quant(x, kind):
    """What ggml's CPU mul_mat does to the ACTIVATION before a dot with a quantized weight row
    (the weight type's vec_dot_type): Q8_0 = int8 per 32 values with an fp16 scale, Q8_K = int8 per 256."""
    if kind is None: return x
    sh = x.shape
    if kind == 'F16': return x.astype(np.float16).astype(np.float32)
    if kind == 'Q8_0':
        b = x.reshape(-1, 32).astype(np.float32)
        d = (np.abs(b).max(-1, keepdims=True) / 127.0).astype(np.float32)
        q = np.round(np.where(d > 0, b / np.where(d > 0, d, 1), 0))
        return (q * d.astype(np.float16).astype(np.float32)).reshape(sh).astype(np.float32)
    b = x.reshape(-1, 256).astype(np.float32)
    i = np.abs(b).argmax(-1); mx = b[np.arange(b.shape[0]), i][:, None]
    isc = np.where(mx != 0, -127.0 / np.where(mx != 0, mx, 1), 0).astype(np.float32)
    q = np.minimum(127, np.round(isc * b))
    return (q * np.where(isc != 0, 1.0 / np.where(isc != 0, isc, 1), 0).astype(np.float32)).reshape(sh).astype(np.float32)

class Ref:
    def __init__(self, model, dump=None):
        self.cpu_emul = os.environ.get('QWEN4_REF_GGML_CPU', '0') == '1'   # mimic ggml's CPU activation quantization
        self.md = model; self.dump_dir = dump
        g = model.m
        self.n_embd = g('embedding_length'); self.n_layer_all = g('block_count')
        self.n_layer = self.n_layer_all - g('nextn_predict_layers', 0)
        self.eps = g('attention.layer_norm_rms_epsilon')
        self.hc = g('hyper_connection.count'); self.hc_lr = g('hyper_connection.low_rank')
        self.n_head = g('attention.head_count'); self.n_head_kv = g('attention.head_count_kv')
        self.hd = g('attention.key_length'); self.n_rot = g('rope.dimension_count'); self.rope_base = g('rope.freq_base')
        self.n_expert = g('expert_count'); self.n_used = g('expert_used_count')
        self.kh = g('ssm.group_count'); self.vh = g('ssm.time_step_rank'); self.sd = g('ssm.state_size'); self.conv_k = g('ssm.conv_kernel')
        recr = g('attention.recurrent_layers')
        self.is_recr = [bool(x) for x in recr] if recr is not None else [(i + 1) % g('full_attention_interval', 4) != 0 for i in range(self.n_layer_all)]
        self.ple_layers = list(g('ple.layers', []) or [])
        # sparse attention (QSA): each position attends the best top_k / ratio complete blocks of `ratio` positions and its incomplete tail
        self.qsa = os.environ.get('QWEN4_REF_DENSE', '0') != '1'                            # 1: attend everything (what the selection is measured against)
        self.idx_heads = g('attention.indexer.head_count', 0); self.idx_dim = g('attention.indexer.key_length', 0); self.idx_top_k = g('attention.indexer.top_k', 0)
        ratios = g('attention.compress_ratios'); self.ratio = [int(r) for r in ratios] if ratios is not None else [0] * self.n_layer_all
        self.kept = {}           # per attention block: the kept blocks [T, n_blocks] bool, where a selection took place
        self.dumped = {}
        self.want_all = False    # also keep the logits of every position (tiny models only)
        self.res_after = []      # the residual [T, hc, n_embd] after each block
        self.rows = None         # PLE rows [T, n_heads]
        self.trace = []          # per block: the selected expert ids [T, n_used]

    def d(self, name, x):
        if self.dump_dir:
            os.makedirs(self.dump_dir, exist_ok=True)
            a = np.ascontiguousarray(x, dtype='<f4'); a.tofile(os.path.join(self.dump_dir, name + '.f32'))
            self.dumped[name] = list(a.shape)

    def aq(self, name, x):
        if not self.cpu_emul: return x
        n = self.md.gguf.GGMLQuantizationType(self.md.index[name][2]).name
        kind = {'F32': None, 'F16': 'F16', 'BF16': None, 'Q8_0': 'Q8_0', 'IQ4_NL': 'Q8_0'}.get(n, 'Q8_K')
        return act_quant(x, kind)

    def lin(self, name, x):
        return self.aq(name + '.weight', x) @ self.md.w(name + '.weight').T

    # Hyper-connection mixer: res [T, hc, n_embd] -> mixed [T, n_embd], inject [T, hc] (None for the head).
    def hc_mix(self, res, pfx, tag):
        T = res.shape[0]; hc = self.hc
        gamma = self.md.w(f'{pfx}_norm.weight').reshape(hc, self.n_embd)
        xn = (rms(res, self.eps) * gamma).reshape(T, hc * self.n_embd)
        inject = None
        if self.md.has(f'{pfx}_down_inject.weight'):
            li = self.lin(f'{pfx}_down_inject', xn) / hc
            lo, inject = li[:, :-hc], li[:, -hc:]
        else:
            lo = self.lin(f'{pfx}_down', xn) / hc
            if self.md.has(f'{pfx}_inject.weight'): inject = self.lin(f'{pfx}_inject', xn) / hc
        gate = self.lin(f'{pfx}_up', silu(lo))
        mixed = (xn * sigmoid(gate)).reshape(T, hc, self.n_embd).mean(axis=1, dtype=np.float32)
        self.d(f'{tag}_mixed', mixed)
        if inject is not None: self.d(f'{tag}_inject', inject)
        return mixed, inject

    @staticmethod
    def hc_combine(res, out, inject):
        return res + out[:, None, :] * (2.0 * sigmoid(inject))[:, :, None]

    def rope(self, x, pos):
        """x [T, H, D]; NeoX pairing (i, i + n_rot/2) over the first n_rot dims. pos [T, 3]: time, row, column (the same number in text). Pair i turns by the row where i % 3 == 1, by the column
        where i % 3 == 2, as far as their sections go, else by the time (interleaved M-RoPE: transformers modeling_qwen4_moe.py recomposition_frequencies)."""
        n = self.n_rot; h = n // 2; i = np.arange(h); sec = self.md.m('rope.dimension_sections', [11, 11, 10])
        which = np.where((i % 3 == 1) & (i < 3 * sec[1]), 1, np.where((i % 3 == 2) & (i < 3 * sec[2]), 2, 0))
        theta = pos[:, which].astype(np.float64) * (self.rope_base ** (-2.0 * i / n))[None, :]
        c = np.cos(theta).astype(np.float32)[:, None, :]; s = np.sin(theta).astype(np.float32)[:, None, :]
        y = x.copy(); a = x[..., :h]; b = x[..., h:n]
        y[..., :h] = a * c - b * s; y[..., h:n] = a * s + b * c
        return y

    def attn(self, x, il, pos):
        T = x.shape[0]; H = self.n_head; KV = self.n_head_kv; D = self.hd; p = f'blk.{il}'
        qf = self.lin(f'{p}.attn_q', x).reshape(T, H, 2 * D)
        q, gate = qf[..., :D], qf[..., D:].reshape(T, H * D)
        k = self.lin(f'{p}.attn_k', x).reshape(T, KV, D); v = self.lin(f'{p}.attn_v', x).reshape(T, KV, D)
        q = rms(q, self.eps) * self.md.w(f'{p}.attn_q_norm.weight'); k = rms(k, self.eps) * self.md.w(f'{p}.attn_k_norm.weight')
        q = self.rope(q, pos); k = self.rope(k, pos)
        grp = H // KV
        out = np.zeros((T, H, D), np.float32)
        mask = np.triu(np.full((T, T), -np.inf, np.float32), 1)
        if self.qsa and self.ratio[il] > 1: mask = self.qsa_mask(x, il, pos, mask)
        for h in range(H):
            sc = (q[:, h] @ k[:, h // grp].T) / np.sqrt(np.float32(D)) + mask
            sc = np.exp(sc - sc.max(axis=1, keepdims=True)); sc /= sc.sum(axis=1, keepdims=True)
            out[:, h] = sc @ v[:, h // grp]
        self.d(f'l{il}_attn_pregate', out)
        return self.lin(f'{p}.attn_output', out.reshape(T, H * D) * sigmoid(gate))

    def qsa_mask(self, x, il, pos, mask):
        """QSA (llama.cpp build_qsa_sel): a block of R positions is scored by one key, the mean of its raw indexer keys, normed and rotated to its first
        position; score = sum over the indexer heads of max(0, q . key) / sqrt(dim). Position p sees the (p + 1) // R blocks that end at or before it, keeps
        the best top_k // R of them, and always its tail, the last (p + 1) % R positions. No more blocks than that: plain dense attention."""
        T = x.shape[0]; R = self.ratio[il]; D = self.idx_dim; IH = self.idx_heads; p = f'blk.{il}.indexer'; budget = self.idx_top_k // R; n = T // R
        if n <= budget: return mask
        raw = self.lin(f'{p}.k_proj', x)
        key = rms(raw[:n * R].reshape(n, R, D).mean(axis=1), self.eps) * self.md.w(f'{p}.k_norm.weight')
        key = self.rope(key[:, None, :], pos[:n * R:R])[:, 0]
        q = self.rope(rms(self.lin(f'{p}.q_proj', x).reshape(T, IH, D), self.eps) * self.md.w(f'{p}.q_norm.weight'), pos)
        score = np.zeros((T, n), np.float32)
        for h in range(IH): score += np.maximum(q[:, h] @ key.T, 0)
        score /= np.sqrt(np.float32(D))
        keep = np.arange(n)[None, :] < ((np.arange(T) + 1) // R)[:, None]                    # visible
        margin = np.inf
        for t in range(T):
            v = (t + 1) // R
            if v <= budget: continue
            o = np.argsort(-score[t, :v], kind='stable'); keep[t] = False; keep[t, o[:budget]] = True
            margin = min(margin, float(score[t, o[budget - 1]] - score[t, o[budget]]))
        self.kept[il] = keep; self.d(f'l{il}_qsa_score', score)
        print(f'layer {il:2d} QSA: {n} blocks, {budget} kept, the last position drops {int(n - keep[-1].sum())}; smallest gap at the cut {margin:.2e}', file=sys.stderr, flush=True)
        cells = np.repeat(keep, R, axis=1); m = np.full((T, T), -np.inf, np.float32); m[:, :n * R][cells] = 0
        for t in range(T): m[t, (t + 1) // R * R:t + 1] = 0
        return m

    def gdn(self, x, il):
        T = x.shape[0]; KH, VH, S, K = self.kh, self.vh, self.sd, self.conv_k; p = f'blk.{il}'
        kd, vd = KH * S, VH * S; C = 2 * kd + vd
        if self.md.has(f'{p}.attn_qkv_gate.weight'):
            qz = self.lin(f'{p}.attn_qkv_gate', x); qkv, z = qz[:, :C], qz[:, C:]
        else:
            qkv, z = self.lin(f'{p}.attn_qkv', x), self.lin(f'{p}.attn_gate', x)
        if self.md.has(f'{p}.ssm_beta_alpha.weight'):
            ba = self.lin(f'{p}.ssm_beta_alpha', x); beta, alpha = ba[:, :VH], ba[:, VH:]
        else:
            beta, alpha = self.lin(f'{p}.ssm_beta', x), self.lin(f'{p}.ssm_alpha', x)
        beta = sigmoid(beta)
        g = softplus(alpha + self.md.w(f'{p}.ssm_dt.bias')) * self.md.w(f'{p}.ssm_a')   # ssm_a is -exp(A_log) already
        cw = self.md.w(f'{p}.ssm_conv1d.weight')                                        # [C, K]
        pad = np.concatenate([np.zeros((K - 1, C), np.float32), qkv], 0)
        conv = np.zeros((T, C), np.float32)
        for j in range(K): conv += pad[j:j + T] * cw[:, j][None, :]
        conv = silu(conv)
        self.d(f'l{il}_gdn_conv', conv)
        q = conv[:, :kd].reshape(T, KH, S); k = conv[:, kd:2 * kd].reshape(T, KH, S); v = conv[:, 2 * kd:].reshape(T, VH, S)
        l2 = lambda a: a / np.sqrt((a.astype(np.float64) ** 2).sum(-1, keepdims=True) + self.eps).astype(np.float32)
        q, k = l2(q), l2(k)
        kidx = np.arange(VH) % KH                       # v-head hv reads k-head hv % KH (ggml_repeat tiles)
        st = np.zeros((VH, S, S), np.float64)           # [hv, k, v]
        out = np.zeros((T, VH, S), np.float32)
        qs = 1.0 / np.sqrt(S)
        for t in range(T):
            kt = k[t][kidx].astype(np.float64); qt = q[t][kidx].astype(np.float64) * qs
            st *= np.exp(g[t].astype(np.float64))[:, None, None]
            kv = np.einsum('hkv,hk->hv', st, kt)
            delta = (v[t].astype(np.float64) - kv) * beta[t].astype(np.float64)[:, None]
            st += kt[:, :, None] * delta[:, None, :]
            out[t] = np.einsum('hkv,hk->hv', st, qt)
        self.d(f'l{il}_gdn_scan', out)
        o = rms(out, self.eps) * self.md.w(f'{p}.ssm_norm.weight') * sigmoid(z).reshape(T, VH, S)   # sigmoid gate (qwen35: silu)
        return self.lin(f'{p}.ssm_out', o.reshape(T, vd))

    def ffn(self, x, il):
        T = x.shape[0]; p = f'blk.{il}'; E = self.n_expert; n_ff = self.md.index[f'{p}.ffn_gate_exps.weight'][1][1]
        logits = self.lin(f'{p}.ffn_gate_inp', x)
        pr = np.exp(logits - logits.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
        sel = np.argsort(-pr, axis=-1, kind='stable')[:, :self.n_used]
        out = np.zeros((T, self.n_embd), np.float32)
        cache = {}
        def expert(e):
            if e not in cache:
                cache[e] = (self.md.w(f'{p}.ffn_gate_exps.weight', (e * n_ff, (e + 1) * n_ff)),
                            self.md.w(f'{p}.ffn_up_exps.weight', (e * n_ff, (e + 1) * n_ff)),
                            self.md.w(f'{p}.ffn_down_exps.weight', (e * self.n_embd, (e + 1) * self.n_embd)))
            return cache[e]
        xg = self.aq(f'{p}.ffn_gate_exps.weight', x); xu = self.aq(f'{p}.ffn_up_exps.weight', x)
        for t in range(T):
            wts = pr[t, sel[t]]; wts = wts / wts.sum()
            for e, wt in zip(sel[t], wts):
                ge, up, dn = expert(int(e))
                h = silu(ge @ xg[t]) * (up @ xu[t])
                out[t] += wt * (dn @ self.aq(f'{p}.ffn_down_exps.weight', h))
        self.d(f'l{il}_moe', out)
        self.sel = sel; self.trace.append(sel.astype(np.int16))
        sh = self.lin(f'{p}.ffn_down_shexp', silu(self.lin(f'{p}.ffn_gate_shexp', x)) * self.lin(f'{p}.ffn_up_shexp', x))
        sg = sigmoid(x @ self.md.w(f'{p}.ffn_gate_inp_shexp.weight').reshape(-1))[:, None]
        return out + sh * sg

    # PLE n-gram hash rows: [T, n_heads] row ids into per_layer_token_embd.
    def ple_rows(self, tokens):
        g = self.md.m; n_gram = g('ple.ngram_size'); per = g('ple.heads_per_ngram'); eos = g('ple.eos_token_id')
        mult = [int(v) for v in g('ple.layer_multipliers')]; offs = [int(v) for v in g('ple.head_offsets')]
        voc = [int(v) for v in g('ple.head_vocab_sizes')]
        M = (1 << 64) - 1; rows = []
        for i, tok in enumerate(tokens):
            ctx = [int(tok)]; cut = False
            for s in range(1, n_gram):
                t = -1 if (cut or i - s < 0) else int(tokens[i - s])
                cut = cut or t < 0 or t == eos
                ctx.append(eos if cut else t)
            r = []
            for n in range(2, n_gram + 1):
                mixed = (ctx[0] * mult[0]) & M
                for j in range(1, n): mixed ^= (ctx[j] * mult[j]) & M
                for gi in range(per):
                    h = (n - 2) * per + gi
                    r.append(mixed % voc[h] + offs[h])
            rows.append(r)
        return np.array(rows, dtype=np.int64)

    def ple_embd(self, tokens):
        rows = self.ple_rows(tokens); T, NH = rows.shape; self.rows = rows
        name = 'per_layer_token_embd.weight'; ne0 = self.md.index[name][1][0]
        hd = self.md.m('embedding_length_per_layer_input')
        if ne0 == 2 * hd:   # row-paired table: stored row r holds rows 2r, 2r+1
            e = self.md.rows(name, rows.reshape(-1) >> 1).reshape(T * NH, 2, hd)
            e = e[np.arange(T * NH), rows.reshape(-1) & 1]
        else:
            e = self.md.rows(name, rows.reshape(-1))
        self.d('ple_rows', rows.astype(np.float32))
        return e.reshape(T, NH * hd)

    def ple(self, emb, res, il):
        T = res.shape[0]; hc = self.hc; n = self.n_embd; p = f'blk.{il}'; g = self.md.m
        gn = lambda a, w: rms(a.reshape(T, hc, n), self.eps) * self.md.w(f'{p}.{w}.weight').reshape(hc, n)
        key = gn(self.lin(f'{p}.ple_key', emb), 'ple_norm_key'); value = self.lin(f'{p}.ple_value', emb)
        query = gn(res, 'ple_norm_query')
        s = (key * query).sum(-1) / np.sqrt(np.float32(n))
        gate = sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
        gated = value[:, None, :] * gate[:, :, None]
        x = gn(gated, 'ple_norm_conv').reshape(T, hc * n)
        K = g('ple.conv_kernel'); dil = g('ple.ngram_size'); hist = (K - 1) * dil
        cw = self.md.w(f'{p}.ple_conv1d.weight').reshape(hc * n, K)
        pad = np.concatenate([np.zeros((hist, hc * n), np.float32), x], 0)
        conv = np.zeros_like(x)
        for k in range(K): conv += pad[k * dil:k * dil + T] * cw[:, k][None, :]    # x[t - (K-1-k)*dil]
        conv = silu(conv).reshape(T, hc, n)
        self.d(f'l{il}_ple_gate', gate); self.d(f'l{il}_ple_conv', conv)
        return res + gated + conv

    @staticmethod
    def positions(T, pictures=()):
        """[T, 3]. pictures: (first token's index, rows, columns, values). A picture at position p has time p, row p + y, column p + x; the text behind it goes on at p + max(rows, columns)."""
        pos = np.zeros((T, 3), np.int64); at = i = 0
        for start, rows, cols, _ in list(pictures) + [(T, 0, 0, None)]:
            n = start - i; pos[i:start] = (at + np.arange(n))[:, None]; at += n; i = start
            for k in range(rows * cols): pos[i + k] = (at, at + k // cols, at + k % cols)
            i += rows * cols; at += max(rows, cols)
        return pos

    def embed(self, tokens, pictures):
        x = self.md.rows('token_embd.weight', tokens).copy()
        for start, rows, cols, values in pictures: x[start:start + rows * cols] = values
        return x

    def forward(self, tokens, max_layers=None, pictures=()):
        tokens = np.asarray(tokens, dtype=np.int64); T = len(tokens); pos = self.positions(T, pictures)
        x = self.embed(tokens, pictures); self.d('embd', x)
        res = np.repeat(x[:, None, :], self.hc, axis=1)
        ple_emb = self.ple_embd(tokens) if self.ple_layers else None
        if ple_emb is not None: self.d('ple_embd', ple_emb)
        L = self.n_layer if max_layers is None else min(max_layers, self.n_layer)
        for il in range(L):
            p = f'blk.{il}'
            if il in self.ple_layers: res = self.ple(ple_emb, res, il); self.d(f'l{il}_ple_out', res)
            cur, inj = self.hc_mix(res, f'{p}.hc_attn', f'l{il}_attn')
            cur = self.gdn(cur, il) if self.is_recr[il] else self.attn(cur, il, pos)
            self.d(f'l{il}_mixer', cur)
            res = self.hc_combine(res, cur, inj)
            cur, inj = self.hc_mix(res, f'{p}.hc_ffn', f'l{il}_ffn')
            cur = self.ffn(cur, il); self.d(f'l{il}_ffn_out', cur)
            self.d(f'l{il}_sel', self.sel.astype(np.float32))
            res = self.hc_combine(res, cur, inj); self.d(f'l{il}_out', res); self.res_after.append(res.copy())
            print(f'layer {il:2d} {"gdn " if self.is_recr[il] else "attn"} |res| {np.abs(res).mean():.5f}', file=sys.stderr, flush=True)
        cur, _ = self.hc_mix(res, 'output_hc', 'head')
        out_name = 'output.weight' if self.md.has('output.weight') else 'token_embd.weight'
        # Only the last row's logits: the output matrix is 2048 x 248320.
        self.block_res = getattr(self, 'block_res', None)
        self.all_logits = (self.aq(out_name, cur) @ self.md.w(out_name).T) if self.want_all else None
        logits = self.md.w(out_name) @ self.aq(out_name, cur[-1])
        self.d('logits_last', logits)
        if self.dump_dir:
            json.dump(self.dumped, open(os.path.join(self.dump_dir, 'shapes.json'), 'w'), indent=1)
        return logits

    # The MTP block (llama.cpp graph_mtp): row p takes the token at p and h[p - 1], the trunk's residual before its final mixer (zero for p = 0),
    # and predicts the token at p + 1, which the trunk only predicts once it has run p itself. tokens [T], h [T, hc, n_embd] already shifted. Returns the logits [T, vocab] and the block's own residual, the h of the next draft.
    def mtp(self, tokens, h, pictures=()):
        tokens = np.asarray(tokens, dtype=np.int64); T = len(tokens); il = self.n_layer; p = f'blk.{il}'; n = self.n_embd; pos = self.positions(T, pictures)
        flat = h.reshape(T, self.hc * n)
        hn = (rms(flat, self.eps) * self.md.w(f'{p}.nextn.hnorm.weight').reshape(-1)).reshape(T, self.hc, n)
        en = rms(self.embed(tokens, pictures), self.eps) * self.md.w(f'{p}.nextn.enorm.weight').reshape(-1)
        res = self.lin(f'{p}.nextn.eh_proj', np.concatenate([np.repeat(en[:, None, :], self.hc, axis=1), hn], axis=-1).reshape(T * self.hc, 2 * n)).reshape(T, self.hc, n)
        cur, inj = self.hc_mix(res, f'{p}.hc_attn', 'mtp_attn'); res = self.hc_combine(res, self.attn(cur, il, pos), inj)
        cur, inj = self.hc_mix(res, f'{p}.hc_ffn', 'mtp_ffn'); res = self.hc_combine(res, self.ffn(cur, il), inj)
        cur, _ = self.hc_mix(res, f'{p}.nextn.hc_head', 'mtp_head')
        return cur @ self.md.w('output.weight').T, res

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', required=True); ap.add_argument('--tokens', help='comma separated ids, or @file')
    ap.add_argument('--trace', help='save the routed expert ids as .npy int16 [T, n_blocks, n_used]')
    ap.add_argument('--top', type=int, default=20); ap.add_argument('--dump'); ap.add_argument('--layers', type=int)
    a = ap.parse_args()
    md = Model(a.gguf); ref = Ref(md, a.dump)
    src = open(a.tokens[1:]).read() if a.tokens.startswith('@') else a.tokens
    toks = [int(t) for t in src.replace('\n', ',').split(',') if t.strip()]
    logits = ref.forward(toks, a.layers).astype(np.float64)
    lp = logits - (logits.max() + np.log(np.exp(logits - logits.max()).sum()))
    if a.trace: np.save(a.trace, np.stack(ref.trace, axis=1))
    vocab = md.meta.get('tokenizer.ggml.tokens')
    for i in np.argsort(-lp)[:a.top]:
        print(f'{int(i)}\t{lp[i]:.5f}\t{vocab[i]!r}')
