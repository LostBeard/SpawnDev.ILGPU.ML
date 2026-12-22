"""gpt-oss in numpy, straight from the formulas of openai/gpt-oss (gpt_oss/torch/model.py), reading either kind of GGUF file:
llama.cpp's (arch gpt-oss) or Ollama's (arch gptoss). Whole context, no cache: an oracle for one or two blocks, or for a tiny model.

  python gptoss_ref.py --gguf <cut.gguf> --greedy <greedy_llama.py's json> [--case long] [--truncate]
prints, for every fed token, how far the log-probabilities are from llama.cpp's top 5. --truncate: YaRN's range rounded to whole
numbers, as llama.cpp does it for every model; OpenAI's config.json has "truncate": false.
"""
import argparse, json, math
import numpy as np
import gguf
from gguf import quants

class Model:
    def __init__(self, path):
        r = gguf.GGUFReader(path)
        self.t = {t.name: t for t in r.tensors}
        self.a = r.get_field('general.architecture').contents()
        self.r = r; self.cache = {}
        k = lambda n, d=None: self.key(n, d)
        self.blocks, self.heads, self.kv, self.dim = k('block_count'), k('attention.head_count'), k('attention.head_count_kv'), k('attention.key_length')
        self.experts, self.used, self.window = k('expert_count'), k('expert_used_count'), k('attention.sliding_window')
        self.eps, self.base = k('attention.layer_norm_rms_epsilon', 1e-5), k('rope.freq_base')
        self.factor, self.context = k('rope.scaling.factor', 1.0), k('rope.scaling.original_context_length', 4096) or 4096
        self.fast, self.slow = k('rope.scaling.yarn_beta_fast', 32.0), k('rope.scaling.yarn_beta_slow', 1.0)
    def key(self, n, d=None):
        f = self.r.get_field(f'{self.a}.{n}'); return f.contents() if f else d
    def has(self, *names): return next((n for n in names if n in self.t), None)
    def w(self, *names):
        n = self.has(*names)
        if n is None: raise KeyError(names)
        if n not in self.cache:
            t = self.t[n]; self.cache[n] = np.array(t.data, np.float32) if t.tensor_type.name == 'F32' else quants.dequantize(t.data, t.tensor_type).astype(np.float32)
        return self.cache[n]
    def expert(self, n, e):
        if (n, e) not in self.cache:
            t = self.t[n]; self.cache[n, e] = np.array(t.data[e], np.float32) if t.tensor_type.name == 'F32' else quants.dequantize(t.data[e], t.tensor_type).astype(np.float32)
        return self.cache[n, e]
    def row(self, ids):
        t = self.t['token_embd.weight']; d = t.data[np.array(ids)]
        return np.array(d, np.float32) if t.tensor_type.name == 'F32' else quants.dequantize(d, t.tensor_type).astype(np.float32)

    def rotation(self, n, yarn=True, truncate=False, magnitude=True):
        half = self.dim // 2; freq = self.base ** (-np.arange(half) * 2 / self.dim); m = 1.0
        if yarn and self.factor > 1:
            at = lambda turns: half * math.log(self.context / (turns * 2 * math.pi)) / math.log(self.base)
            low, high = at(self.fast), at(self.slow)
            if truncate: low, high = math.floor(low), math.ceil(high)
            low, high = max(low, 0), min(high, self.dim - 1)
            keep = 1 - np.clip((np.arange(half) - low) / (high - low), 0, 1)
            freq = freq / self.factor * (1 - keep) + freq * keep
            if magnitude: m = 0.1 * math.log(self.factor) + 1
        angle = np.arange(n)[:, None] * freq
        return np.cos(angle) * m, np.sin(angle) * m

    def logits(self, ids, last=False, sinks=True, windows=True, limit=7.0, period=2, **rope):
        n, H, K, d = len(ids), self.heads, self.kv, self.dim
        rms = lambda x, w: x / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + self.eps) * w
        cos, sin = self.rotation(n, **rope)
        def rot(x):
            a, b = x[..., :d // 2], x[..., d // 2:]; c, s = cos[:, None], sin[:, None]
            return np.concatenate([a * c - b * s, a * s + b * c], -1)
        x = self.row(ids).astype(np.float64); i = np.arange(n)
        for l in range(self.blocks):
            p = f'blk.{l}.'
            lin = lambda t, v: v @ self.w(p + t + '.weight').T + self.w(p + t + '.bias')
            y = rms(x, self.w(p + 'attn_norm.weight'))
            q, k, v = lin('attn_q', y).reshape(n, H, d), lin('attn_k', y).reshape(n, K, d), lin('attn_v', y).reshape(n, K, d)
            q, k = rot(q), rot(k); k, v = np.repeat(k, H // K, 1), np.repeat(v, H // K, 1)
            score = np.einsum('ahd,bhd->hab', q, k) / math.sqrt(d)
            hidden = i[None, :] > i[:, None]
            if windows and l % period == 0: hidden = hidden | (i[:, None] - i[None, :] >= self.window)
            score = np.where(hidden, -np.inf, score)
            if sinks: score = np.concatenate([score, np.broadcast_to(self.w(p + 'attn_sinks.weight', p + 'attn_sinks')[:, None, None], (H, n, 1))], -1)
            weight = np.exp(score - score.max(-1, keepdims=True)); weight = (weight / weight.sum(-1, keepdims=True))[..., :n]
            x = x + lin('attn_output' if self.has(p + 'attn_output.weight') else 'attn_out', np.einsum('hab,bhd->ahd', weight, v).reshape(n, H * d))
            y = rms(x, self.w(p + 'ffn_norm.weight', p + 'post_attention_norm.weight'))
            route = lin('ffn_gate_inp', y); pick = np.argsort(-route, -1, kind='stable')[:, :self.used]
            g = np.take_along_axis(route, pick, -1); g = np.exp(g - g.max(-1, keepdims=True)); g /= g.sum(-1, keepdims=True)
            add = np.zeros_like(x)
            for e in np.unique(pick):
                t, s = np.nonzero(pick == e)
                part = lambda name, v: v @ self.expert(p + f'ffn_{name}_exps.weight', e).T + self.w(p + f'ffn_{name}_exps.bias')[e]
                a, b = np.minimum(part('gate', y[t]), limit), np.clip(part('up', y[t]), -limit, limit)
                np.add.at(add, t, g[t, s][:, None] * part('down', a / (1 + np.exp(-1.702 * a)) * (b + 1)))
            x = x + add
        return rms(x[-1:] if last else x, self.w('output_norm.weight')) @ self.w('output.weight').T

def log_softmax(v): v = v - v.max(-1, keepdims=True); return v - np.log(np.exp(v).sum(-1, keepdims=True))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', required=True); ap.add_argument('--greedy', required=True); ap.add_argument('--case'); ap.add_argument('--truncate', action='store_true')
    a = ap.parse_args(); m = Model(a.gguf)
    for c in json.load(open(a.greedy)):
        if a.case and c['name'] != a.case: continue
        ids, first = c['prompt'] + c['tokens'][:-1], len(c['prompt']) - 1
        lp = log_softmax(m.logits(ids, truncate=a.truncate)[first:])
        far = [max(abs(lp[s][t] - v) for t, v in top) for s, top in enumerate(c['top5'])]
        print(f"{c['name']}: {sum(int(lp[s].argmax()) == t for s, t in enumerate(c['tokens']))} of {len(far)} top tokens, by step {' '.join(f'{x:.3f}' for x in far)}", flush=True)
