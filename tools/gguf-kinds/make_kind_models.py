"""Small language models of many kinds (general.architecture) with random weights, and what llama.cpp computes with them.

  python make_kind_models.py --server <llama-server> --out <gguf-kinds.json> [--only name,name] [--keep <dir>]

The file it writes describes every model (header keys, tensors) and holds the log-probabilities of llama.cpp for a short and a long prompt and the tokens after them. The weights are not in it: both
sides compute them from the case's number, the tensor's place and the value's place (values() here, KindModelWeights in MLTestBase.GgufKindsTests.cs). So a kind is a few lines, and every rule of it that
the library has wrong changes the numbers. The Gemma kinds need a llama.cpp built without GGML_GELU_FP16 (ggml/src/ggml-cpu/vec.h): it takes their GELU from a table in half precision, which moves the
numbers by up to 0.01, enough to hide a wrong rule. Which rules a kind has: src/models/<kind>.cpp of llama.cpp (MIT).
"""
import argparse, json, math, os, struct, subprocess, tempfile, time, urllib.request
import numpy as np

EMBD, HEADS, KV, HEAD, FF, VOCAB, WINDOW = 64, 4, 2, 16, 96, 96, 16
SHORT = [5, 17, 80, 33, 9]; LONG = [(7 * i * i + 13 * i + 4) % (VOCAB - 3) + 3 for i in range(40)]; STEPS = 5


def values(case, tensor, count, center, spread):
    with np.errstate(over='ignore'):
        z = (np.uint64(case) << np.uint64(52)) + (np.uint64(tensor) << np.uint64(32)) + np.arange(1, count + 1, dtype=np.uint64)
        z = z * np.uint64(0x9E3779B97F4A7C15); z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9); z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB); z = z ^ (z >> np.uint64(31))
    return (center + spread * ((z >> np.uint64(40)).astype(np.float64) / (1 << 24) - .5)).astype(np.float32)


class Model:
    """The description of one small model: keys and tensors in the order they are added."""
    def __init__(self, name, kind, layers=4, embd=EMBD, heads=HEADS, kv=KV, head=HEAD, ff=FF, tied=True, embedding=1.2, **keys):
        self.name, self.kind, self.layers, self.embd, self.heads, self.kv, self.head, self.ff = name, kind, layers, embd, heads, kv, head, ff; self.meta, self.tensors = {}, []
        self.key('block_count', layers); self.key('context_length', 256); self.key('embedding_length', embd); self.key('feed_forward_length', ff); self.key('attention.head_count', heads); self.key('attention.head_count_kv', kv)
        self.key('attention.key_length', head); self.key('attention.value_length', head); self.key('rope.dimension_count', head); self.key('rope.freq_base', 10000.0); self.key('attention.layer_norm_rms_epsilon', 1e-5); self.key('vocab_size', VOCAB)
        for k, v in keys.items(): self.key(k.replace('__', '.'), v)
        self.add('token_embd.weight', [embd, VOCAB], 0, embedding); self.norm('output_norm')
        if not tied: self.linear('output', embd, VOCAB, 2)

    def key(self, name, value): self.meta[f'{self.kind}.{name}'] = value; return self
    def drop(self, *names):
        for n in names: del self.meta[f'{self.kind}.{n}']
        return self
    def add(self, name, ne, center, spread): self.tensors.append([name, ne, center, round(spread, 4)]); return self
    def norm(self, name, size=None): return self.add(name + '.weight', [size or self.embd], 1, .8)
    def linear(self, name, a, b, gain=1.5, bias=False):
        self.add(name + '.weight', [a, b], 0, gain * math.sqrt(12 / a))
        return self.add(name + '.bias', [b], 0, .6) if bias else self

    def attention(self, b, bias=False, out_bias=False, qk=None, fused=False):
        q, k = self.heads * self.head, self.kv * self.head
        if fused: self.linear(b + 'attn_qkv', self.embd, q + 2 * k, 1.5, bias)
        else: self.linear(b + 'attn_q', self.embd, q, 1.5, bias); self.linear(b + 'attn_k', self.embd, k, 1.5, bias); self.linear(b + 'attn_v', self.embd, k, 1.5, bias)
        self.linear(b + 'attn_output', q, self.embd, 1.2, out_bias)
        if qk == 'head': self.norm(b + 'attn_q_norm', self.head); self.norm(b + 'attn_k_norm', self.head)
        if qk in ('all', 'each'): self.norm(b + 'attn_q_norm', q); self.norm(b + 'attn_k_norm', k)

    def gated(self, b, bias=False, fused=False, gate=True):
        if gate and not fused: self.linear(b + 'ffn_gate', self.embd, self.ff, 1.5, bias)
        self.linear(b + 'ffn_up', self.embd, self.ff * (2 if fused else 1), 1.5, bias); self.linear(b + 'ffn_down', self.ff, self.embd, 1.5, bias)

    def experts(self, b, count, used, ff, shared=0, shared_gate=False):
        self.key('expert_count', count); self.key('expert_used_count', used)
        self.linear(b + 'ffn_gate_inp', self.embd, count, 3)
        for n, x, y in (('gate', self.embd, ff), ('up', self.embd, ff), ('down', ff, self.embd)): self.add(b + f'ffn_{n}_exps.weight', [x, y, count], 0, 1.5 * math.sqrt(12 / x))
        if shared:
            for n, x, y in (('gate', self.embd, shared), ('up', self.embd, shared), ('down', shared, self.embd)): self.linear(b + f'ffn_{n}_shexp', x, y)
        if shared_gate: self.add(b + 'ffn_gate_inp_shexp.weight', [self.embd], 0, 1)

    # the two mixers with a state of their own: gated delta net (Qwen3.5) and short convolution (LFM2)
    def delta(self, b, k_heads=2, v_heads=4, dim=16, taps=4, form='qwen35'):      # form: 'ba' = Qwen3-Next, both gates in one matrix by key head; 'in' = its first files, q, k, v and z in one too
        if b == 'blk.0.': self.key('ssm.conv_kernel', taps); self.key('ssm.inner_size', v_heads * dim); self.key('ssm.state_size', dim); self.key('ssm.time_step_rank', v_heads); self.key('ssm.group_count', k_heads)
        channels = (2 * k_heads + v_heads) * dim
        if form == 'in': self.linear(b + 'ssm_in', self.embd, channels + v_heads * dim)
        else: self.linear(b + 'attn_qkv', self.embd, channels); self.linear(b + 'attn_gate', self.embd, v_heads * dim)
        if form == 'qwen35': self.linear(b + 'ssm_alpha', self.embd, v_heads); self.linear(b + 'ssm_beta', self.embd, v_heads)
        else: self.linear(b + 'ssm_ba', self.embd, 2 * v_heads)
        self.add(b + 'ssm_conv1d.weight', [taps, channels], .3, 1); self.add(b + 'ssm_a', [v_heads], -.5, .8); self.add(b + 'ssm_dt.bias', [v_heads], -1, 1); self.norm(b + 'ssm_norm', dim); self.linear(b + 'ssm_out', v_heads * dim, self.embd, 1.2)

    def short_conv(self, b, taps=3):
        self.add(b + 'shortconv.conv.weight', [taps, self.embd], .2, 1.2); self.linear(b + 'shortconv.in_proj', self.embd, 3 * self.embd); self.linear(b + 'shortconv.out_proj', self.embd, self.embd)

    # Mamba 2: in place of the heads (Granite 4 H), beside them (Falcon-H1), or alone
    def mamba(self, b, heads=8, dim=16, states=8, groups=1, taps=4, norm=True):
        inner = heads * dim; channels = inner + 2 * groups * states
        for k, v in (('conv_kernel', taps), ('inner_size', inner), ('state_size', states), ('time_step_rank', heads), ('group_count', groups)): self.key('ssm.' + k, v)
        self.linear(b + 'ssm_in', self.embd, inner + channels + heads); self.add(b + 'ssm_conv1d.weight', [taps, channels], .3, 1); self.add(b + 'ssm_conv1d.bias', [channels], 0, .6); self.add(b + 'ssm_dt.bias', [heads], -2, 3)
        self.add(b + 'ssm_a', [1, heads], -1.5, 2.6); self.add(b + 'ssm_d', [1, heads], 1, .8); self.linear(b + 'ssm_out', inner, self.embd, 1.2)
        if norm: self.add(b + 'ssm_norm.weight', [inner // groups, groups], 1, .8)

    def granite_h(self, attention=(1,), feed=None, **sizes):
        self.key('attention.head_count_kv', [self.kv if l in attention else 0 for l in range(self.layers)])
        for l in range(self.layers):
            b = f'blk.{l}.'; self.norm(b + 'attn_norm'); self.attention(b) if l in attention else self.mamba(b, **sizes); self.norm(b + 'ffn_norm'); feed(self, b) if feed else self.gated(b)
        return self

    def falcon_h(self, **sizes):
        for l in range(self.layers):
            b = f'blk.{l}.'; self.norm(b + 'attn_norm'); self.attention(b); self.mamba(b, **sizes); self.add(b + 'ffn_norm', [self.embd], 1, .8); self.gated(b)
        return self

    def mamba_only(self, **sizes):
        self.drop('attention.head_count_kv', 'attention.key_length', 'attention.value_length', 'rope.dimension_count', 'rope.freq_base'); self.key('attention.head_count', 0); self.key('feed_forward_length', 0)
        for l in range(self.layers): self.norm(f'blk.{l}.attn_norm'); self.mamba(f'blk.{l}.', **sizes)
        return self

    # Nemotron 3: a block is one part. m: Mamba 2, a: attention, f: MLP or experts. Rows of numbers: one for each block that has experts
    def nemotron(self, parts, feed=None, **sizes):
        self.key('attention.head_count_kv', [self.kv if p == 'a' else 0 for p in parts]); self.key('feed_forward_length', [self.ff if p == 'f' else 0 for p in parts])
        for l, p in enumerate(parts):
            b = f'blk.{l}.'; self.norm(b + 'attn_norm')
            if p == 'm': self.mamba(b, **sizes)
            elif p == 'a': self.attention(b)
            elif feed: feed(self, b, l)
            else: self.gated(b, gate=False)
        return self

    # a gate of its own for the output of the heads, and norms before and behind both parts
    def muse(self):
        for l in range(self.layers):
            b = f'blk.{l}.'; self.norm(b + 'attn_norm'); self.attention(b, qk='head'); self.linear(b + 'attn_gate', self.embd, self.heads * self.head); self.norm(b + 'post_attention_norm'); self.norm(b + 'ffn_norm'); self.gated(b); self.norm(b + 'post_ffw_norm')
        return self

    # queries, keys and values in one matrix, one gate for each head
    def spark(self):
        for l in range(self.layers): b = f'blk.{l}.'; self.norm(b + 'attn_norm'); self.attention(b, fused=True); self.linear(b + 'attn_gate', self.embd, self.heads, 3); self.norm(b + 'ffn_norm'); self.gated(b)
        return self

    # norms of the embedding in groups; a gate on the heads and norms for each of them, which its largest model has
    def k2(self, gate=True, dense=1, feed=None):
        for l in range(self.layers):
            b = f'blk.{l}.'; self.norm(b + 'attn_norm'); self.attention(b, qk='each' if gate else None)
            if gate: self.linear(b + 'attn_gate', self.embd, self.heads * self.head)
            self.norm(b + 'ffn_norm'); feed(self, b) if feed and l >= dense else self.gated(b)
        return self

    # a gate for every value of the heads, no norms on queries and keys, experts in all blocks but the first
    def minicpm5(self, feed):
        for l in range(self.layers):
            b = f'blk.{l}.'; self.norm(b + 'attn_norm'); self.attention(b); self.linear(b + 'attn_gate', self.embd, self.heads * self.head); self.norm(b + 'ffn_norm'); feed(self, b) if l > 0 else self.gated(b)
        return self

    # a sink for each head, and which blocks have a window and which turn their keys as two lists of the file
    def flint(self, feed):
        for l in range(self.layers):
            b = f'blk.{l}.'; self.norm(b + 'attn_norm'); self.attention(b, qk='head'); self.add(b + 'attn_sinks.weight', [self.heads], 0, 2); self.norm(b + 'ffn_norm'); feed(self, b) if l > 0 else self.gated(b)
        return self

    def qwen35(self, feed=None, behind=False, form='qwen35'):
        for l in range(self.layers):
            b = f'blk.{l}.'; mtp = behind and l == self.layers - 1; self.norm(b + 'attn_norm')
            if l % 4 != 3 and not mtp: self.delta(b, form=form)
            else:
                q, k = self.heads * self.head, self.kv * self.head; self.linear(b + 'attn_q', self.embd, 2 * q); self.linear(b + 'attn_k', self.embd, k); self.linear(b + 'attn_v', self.embd, k); self.linear(b + 'attn_output', q, self.embd, 1.2)
                self.norm(b + 'attn_q_norm', self.head); self.norm(b + 'attn_k_norm', self.head)
            self.norm(b + 'post_attention_norm'); (feed or (lambda m, b: m.gated(b)))(self, b)
            if mtp: self.linear(b + 'nextn.eh_proj', 2 * self.embd, self.embd); self.norm(b + 'nextn.enorm'); self.norm(b + 'nextn.hnorm')
        return self

    def lfm2(self, attention=(1, 3), feed=None):
        self.key('attention.head_count_kv', [self.kv if l in attention else 0 for l in range(self.layers)]); self.key('shortconv.l_cache', 3); self.tensors[1][0] = 'token_embd_norm.weight'
        for l in range(self.layers):
            b = f'blk.{l}.'; self.norm(b + 'attn_norm'); self.attention(b, qk='head') if l in attention else self.short_conv(b); self.norm(b + 'ffn_norm')
            feed(self, b) if feed and l > 0 else self.gated(b)
        return self

    # LFM2's convolutions, a gate for each head, windows in some blocks and rotary factors in the others, norms behind both parts
    def lfm3(self, attention, windows, taps=7, behind=True):
        n = range(self.layers); self.key('attention.head_count_kv', [self.kv if l in attention else 0 for l in n]); self.key('attention.sliding_window_pattern', [l in windows for l in n]); self.key('attention.sliding_window', WINDOW); self.key('shortconv.l_cache', taps)
        if set(attention) - set(windows): turned(self)
        for l in n:
            b = f'blk.{l}.'; self.norm(b + 'attn_norm')
            if l in attention: self.attention(b, qk='head'); self.linear(b + 'attn_gate', self.embd, self.heads, 3)
            else: self.short_conv(b, taps)
            if behind: self.norm(b + 'post_attention_norm')
            self.norm(b + 'ffn_norm'); self.gated(b)
            if behind: self.norm(b + 'post_ffw_norm')
        return self

    # windows in every block but each third one, whose heads are wider; feed_forward beside the experts
    def gemma4(self, beside=False, wide=24):
        self.key('attention.sliding_window_pattern', [l % 3 != 2 for l in range(self.layers)]); self.key('attention.key_length', wide); self.key('attention.value_length', wide); self.key('attention.key_length_swa', self.head); self.key('attention.value_length_swa', self.head)
        self.key('rope.dimension_count', wide); self.key('rope.dimension_count_swa', self.head); self.key('rope.freq_base_swa', 10000.0); self.key('embedding_length_per_layer_input', 0); self.add('rope_freqs.weight', [wide // 2], 3, 3)
        for l in range(self.layers):
            b = f'blk.{l}.'; self.head, head = self.head if l % 3 != 2 else wide, self.head; self.norm(b + 'attn_norm'); self.attention(b, qk='head'); self.head = head; self.norm(b + 'post_attention_norm'); self.norm(b + 'ffn_norm'); self.gated(b)
            self.norm(b + 'post_ffw_norm'); self.add(b + 'layer_output_scale.weight', [1], .8, .3)
            if not beside: continue
            self.experts(b, 6, 2, 48); self.add(b + 'ffn_gate_inp.scale', [self.embd], 4, 4)
            for n in ('pre_ffw_norm_2', 'post_ffw_norm_1', 'post_ffw_norm_2'): self.norm(b + n)
        return self

    # four residual streams, a way of low rank beside the attention, a row of its own for every token and block; llama.cpp has its sizes (64 and 256) and the first block without keys of its own (20) in the program
    def gemma3n(self, streams=4, rank=64, wide=256):
        E = self.embd; self.key('altup.num_inputs', streams); self.key('altup.active_idx', 0); self.key('embedding_length_per_layer_input', wide); self.key('attention.shared_kv_layers', self.layers - 20)
        self.add('per_layer_token_embd.weight', [wide * self.layers, VOCAB], 0, .3); self.linear('per_layer_model_proj', E, wide * self.layers); self.norm('per_layer_proj_norm', wide)
        for n in ('altup_proj', 'altup_unembd_proj'): self.add(n + '.weight', [E, E, streams - 1], 0, 1.5 * math.sqrt(12 / E))
        for l in range(self.layers):
            b = f'blk.{l}.'
            for n in ('attn_norm', 'ffn_norm', 'altup_router_norm', 'altup_correct_scale'): self.norm(b + n)
            for n in ('post_attention_norm', 'post_ffw_norm', 'post_norm', 'laurel_post_norm'): self.add(b + n + '.weight', [E], .25, .2)      # with 1 instead of .25, 22 blocks make 0.003 of a rounding step
            self.attention(b, qk='head'); self.gated(b); self.linear(b + 'laurel_l', E, rank); self.linear(b + 'laurel_r', rank, E); self.linear(b + 'inp_gate', E, wide); self.linear(b + 'proj', wide, E)
            self.linear(b + 'altup_router', E, streams, 60); self.add(b + 'altup_predict_coef.weight', [streams, streams * streams], 0, .5); self.add(b + 'altup_correct_coef.weight', [streams, streams], 0, 1)
        return self

    def gpt_oss(self):
        for l in range(self.layers):
            b = f'blk.{l}.'; self.norm(b + 'attn_norm'); self.attention(b, out_bias=True); self.add(b + 'attn_sinks.weight', [self.heads], 0, 2); self.norm(b + 'post_attention_norm'); self.experts(b, 4, 2, 48)
            self.add(b + 'ffn_gate_inp.bias', [4], 0, 1)
            for n, x in (('gate', 48), ('up', 48), ('down', self.embd)): self.add(b + f'ffn_{n}_exps.bias', [x, 4], 0, .6)
        return self

    # attention over the depth, short convolutions with a rest, positions as a learned bias of the scores; the looped form runs some blocks several times, steered by what the time before gave
    def inkling(self, full, kv, taps=4, block=2, rel=4, extent=24, padded=VOCAB + 8, scales=False, loop=None):
        E, H, D = self.embd, self.heads, self.head; self.drop('rope.freq_base'); self.tensors.pop()      # output_norm is written again below
        self.key('vocab_size', padded); self.key('vocab_size_unpadded', VOCAB); self.tensors[0][1] = [E, padded]; self.key('rope.dimension_count', 0); self.key('attention.head_count', [H] * self.layers); self.key('attention.head_count_kv', kv)
        self.key('attention.sliding_window', WINDOW); self.key('attention.sliding_window_pattern', [l not in full for l in range(self.layers)]); self.key('shortconv.l_cache', taps); self.key('attn_res.block_size', block)
        self.key('attention.relative_length', rel); self.key('attention.relative_extent', extent); self.key('attention.qk_clip', 5.0); self.key('attention.relative_clip', 2.5); self.key('attention.log_scale_floor', 8); self.key('attention.log_scale_alpha', .4)
        self.key('activation.situ_beta', 1.5); self.key('activation.situ_linear_beta', 2.5); self.key('expert_weights_scale', 2.0); self.key('expert_count', 6); self.key('expert_used_count', 2); self.key('expert_feed_forward_length', 48); self.key('final_logit_softcapping', 9.0)
        self.norm('token_embd_norm'); self.norm('output_norm'); self.add('output_res_query.weight', [E], 0, 3); self.linear('output', E, padded, 4)
        for l in range(self.layers):
            b, k, whole = f'blk.{l}.', kv[l] * D, l in full
            self.linear(b + 'attn_q', E, H * D); self.linear(b + 'attn_k', E, k); self.linear(b + 'attn_v', E, k); self.linear(b + 'attn_output', H * D, E, 1.2); self.linear(b + 'attn_gate', E, H * D)
            self.add(b + 'attn_q_clip.weight', [D, H], 1, .8); self.linear(b + 'attn_sink_proj', E, H, 1); self.linear(b + 'attn_rel', E, rel * H); self.add(b + 'attn_rel_bias.weight', [rel, extent if whole else WINDOW], 0, 2.5); self.add(b + 'attn_rel_clip.weight', [rel, H], 1, .8)
            for n, w in (('attn_k', k), ('attn_v', k), ('attn_post', E), ('ffn_post', E)): self.add(b + n + '_conv.weight', [taps, w], .2, 1.2)
            if whole:
                for n in 'qkv': self.norm(b + f'attn_{n}_inp_norm')
                for n in 'kv': self.linear(b + f'attn_{n}_conv_proj', E, taps * kv[l], .6)
            else: self.norm(b + 'attn_norm')
            if l: self.add(b + 'attn_res_query.weight', [E, 3 if whole else 1], 0, 3)
            self.add(b + 'ffn_res_query.weight', [E], 0, 3); self.norm(b + 'ffn_norm'); self.linear(b + 'ffn_gate_inp', E, 6, 3); self.add(b + 'exp_probs_b.bias', [6], 0, 1)
            self.add(b + 'ffn_gate_up_exps.weight', [E, 96, 6], 0, 1.5 * math.sqrt(12 / E)); self.add(b + 'ffn_down_exps.weight', [48, E, 6], 0, 1.5 * math.sqrt(12 / 48))
            if scales: self.add(b + 'ffn_gate_up_exps.scale', [6], 1, .8); self.add(b + 'ffn_down_exps.scale', [6], 1, .8)
        if loop:
            start, end, count, rank = loop; self.key('loop.start', start); self.key('loop.end', end); self.key('loop.count', count); self.key('loop.gate_rank', rank); self.key('loop.varying', False)
            for l in range(start, end):
                b = f'blk.{l}.'; self.add(b + 'loop_msg_query.weight', [E, 4], 0, 3)
                for n in ('q', 'k', 'v', 'ffn'): self.linear(b + f'loop_{n}_ctrl_down', 2 * E, rank); self.linear(b + f'loop_{n}_ctrl_gain', rank, E); self.linear(b + f'loop_{n}_ctrl_forget', rank, E)
        return self

    # latent attention: one row of keys that holds the values, and two matrices for each head
    # Dory 2.0: M = delta net with several steps a token, * = attention, - = MLP; the blocks in the middle run several times, and each pass has factors of its own
    def dory(self, pattern, entry, looped, loops, steps=3, k_heads=2, v_heads=4, key=8, value=6, taps=4, cond=16, rank=8, mixing=True, mode='per_loop', most=4):
        inner, keys = v_heads * value, k_heads * key
        for k, v in (('input_layer_count', entry), ('recurrent_layer_count', looped), ('output_layer_count', len(pattern) - entry - looped), ('num_loops', loops), ('layer_pattern', pattern), ('recurrent_kv_cache_mode', mode), ('loop_conditioning.hidden_size', cond),
                     ('loop_conditioning.max_loops', most), ('loop_adapter_rank', rank), ('loop_input_mixing', mixing), ('ssm.conv_kernel', taps), ('ssm.inner_size', inner), ('ssm.state_size', key), ('ssm.time_step_rank', v_heads), ('ssm.group_count', k_heads), ('ssm.householder_count', steps)): self.key(k, v)
        self.linear('loop_cond_up', 2 * cond, cond, 1.5, True); self.linear('loop_cond_down', cond, cond, 1.5, True)
        for name in ('entry_gamma', 'entry_beta', 'exit_gate') + (('input_mix',) if mixing else ()): self.linear('loop_' + name, cond, self.embd, .4, True)
        self.linear('state_update', self.embd, self.embd, .8, True); self.norm('loop_entry_norm'); self.add('state_alpha.weight', [self.embd], .5, 2)
        for l, part in enumerate(pattern):
            b = f'blk.{l}.'; self.norm(b + 'attn_norm')
            if l >= entry:
                for name in ('gamma', 'beta', 'gate'): self.linear(b + 'loop_' + name, cond, self.embd, .4, True)
                if rank: self.linear(b + 'loop_adapter_gate', cond, rank, 1, True); self.linear(b + 'loop_adapter_up', rank, self.embd, .8); self.linear(b + 'loop_adapter_down', self.embd, rank, .8)
            if part == '-': self.gated(b, gate=False)
            elif part == '*': self.attention(b)
            else:
                self.linear(b + 'attn_q', self.embd, keys); self.linear(b + 'attn_k', self.embd, steps * keys); self.linear(b + 'attn_v', self.embd, steps * inner); self.linear(b + 'attn_gate', self.embd, inner)
                self.linear(b + 'ssm_alpha', self.embd, v_heads); self.linear(b + 'ssm_beta', self.embd, steps * v_heads); self.add(b + 'ssm_a', [v_heads], -.5, .8); self.add(b + 'ssm_dt.bias', [v_heads], -1, 1)
                self.add(b + 'ssm_conv1d.weight', [taps, steps * inner + (steps + 1) * keys], .3, 1); self.norm(b + 'ssm_norm', inner); self.linear(b + 'ssm_out', inner, self.embd, 1.2)
        return self

    def latent(self, feed, query=24, value=20, pressed=40, turned=8, narrow=0, gate=False, delta=None, full=()):      # delta: what is in the blocks that are not in full
        self.key('attention.key_length', pressed + turned); self.key('attention.value_length', pressed); self.key('attention.key_length_mla', query); self.key('attention.value_length_mla', value); self.key('attention.kv_lora_rank', pressed)
        self.key('attention.q_lora_rank', narrow); self.key('rope.dimension_count', turned); self.key('leading_dense_block_count', 1); self.key('expert_shared_count', 1); self.key('expert_feed_forward_length', 48)
        for l in range(self.layers):
            b = f'blk.{l}.'; self.norm(b + 'attn_norm')
            if delta and l not in full: self.delta_by_channel(b, **delta)
            else:
                if narrow: self.linear(b + 'attn_q_a', self.embd, narrow); self.norm(b + 'attn_q_a_norm', narrow); self.linear(b + 'attn_q_b', narrow, self.heads * query)
                else: self.linear(b + 'attn_q', self.embd, self.heads * query)
                self.linear(b + 'attn_kv_a_mqa', self.embd, pressed + turned); self.norm(b + 'attn_kv_a_norm', pressed)
                self.add(b + 'attn_k_b.weight', [query - turned, pressed, self.heads], 0, 1.5 * math.sqrt(12 / (query - turned))); self.add(b + 'attn_v_b.weight', [pressed, value, self.heads], 0, 1.5 * math.sqrt(12 / pressed))
                if gate: self.linear(b + 'attn_gate', self.embd, self.heads, 3)
                self.linear(b + 'attn_output', self.heads * value, self.embd, 1.2)
            self.norm(b + 'ffn_norm'); feed(self, b) if l else self.gated(b)
        return self

    # Kimi Delta Attention: each channel of a key fades at its own pace. low: the width of the row between two matrices, 0 = one matrix; fade: centre and spread of the factor in it
    def delta_by_channel(self, b, dim=16, taps=4, low=0, fused=False, fade=(-.5, .8)):
        inner = self.heads * dim; self.key('kda.head_dim', dim); self.key('ssm.conv_kernel', taps)
        if fused: self.linear(b + 'attn_qkv', self.embd, 3 * inner)
        else:
            for n in 'qkv': self.linear(b + f'attn_{n}', self.embd, inner)
        for n in 'qkv': self.add(b + f'ssm_conv1d_{n}.weight', [taps, 1, inner], .3, 1)
        for n in 'fg':
            self.linear(b + f'ssm_{n}_a', self.embd, low or inner)
            if low: self.linear(b + f'ssm_{n}_b', low, inner)
        self.linear(b + 'ssm_beta', self.embd, self.heads); self.add(b + 'ssm_a', [1, self.heads], *fade); self.add(b + 'ssm_dt.bias', [inner], -1, 2); self.norm(b + 'ssm_norm', dim); self.linear(b + 'attn_output', inner, self.embd, 1.2)

    def blocks(self, pre=('attn_norm', 'ffn_norm'), post=(), feed=None, **attention):
        for l in range(self.layers):
            b = f'blk.{l}.'
            for n in pre: self.norm(b + n)
            self.attention(b, **attention)
            for n in post: self.norm(b + n)
            (feed or (lambda m, b: m.gated(b)))(self, b)
        return self


BOTH = ('post_attention_norm', 'post_ffw_norm')
def experts(*a, **k): return lambda m, b: m.experts(b, *a, **k)
def chosen(m, b): m.experts(b, 6, 2, 48); m.add(b + 'exp_probs_b.bias', [6], 0, 1)
def shared(m, b, ff):
    for n, x, y in (('gate', m.embd, ff), ('up', m.embd, ff), ('down', ff, m.embd)): m.linear(b + f'ffn_{n}_shexp', x, y)
# experts of which only those of the best groups are chosen
def grouped(count, used, groups, best, ff, bias='exp_probs_b.bias', beside=48):
    def feed(m, b):
        m.key('expert_group_count', groups); m.key('expert_group_used_count', best); m.experts(b, count, used, ff); m.add(b + bias, [count], 0, 1); shared(m, b, beside)
    return feed
# experts without a gate; count, used and ff are numbers, or a row with one for each block
def bare(count, used, ff, latent=0):
    def feed(m, b, l):
        of = lambda v: v[l] if isinstance(v, list) else v; n, w, x = of(count), of(ff), latent or m.embd
        m.key('expert_count', max(count) if isinstance(count, list) else count); m.key('expert_used_count', used); m.key('expert_feed_forward_length', ff)
        m.linear(b + 'ffn_gate_inp', m.embd, n, 3); m.add(b + 'exp_probs_b.bias', [n], 0, 1); m.add(b + 'ffn_up_exps.weight', [x, w, n], 0, 1.5 * math.sqrt(12 / x)); m.add(b + 'ffn_down_exps.weight', [w, x, n], 0, 1.5 * math.sqrt(12 / w))
        if latent: m.linear(b + 'ffn_latent_down', m.embd, x); m.linear(b + 'ffn_latent_up', x, m.embd)
        m.linear(b + 'ffn_up_shexp', m.embd, 80); m.linear(b + 'ffn_down_shexp', 80, m.embd)
    return feed
def turned(m): return m.add('rope_freqs.weight', [m.head // 2], 3, 3)
def long_rope(m):
    half = m.meta['phi3.rope.dimension_count'] // 2; m.add('rope_factors_long.weight', [half], 3, 3); m.add('rope_factors_short.weight', [half], 1.1, .2)
    return m.blocks(fused=True, feed=lambda m, b: m.gated(b, fused=True))

CASES = [lambda: Model('llama', 'llama').blocks(),
    lambda: Model('llama, a head of its own', 'llama', tied=False).blocks(),
    lambda: Model('llama, linear rope scaling', 'llama', rope__scaling__type='linear', rope__scaling__factor=4.0).blocks(),
    lambda: Model('llama, experts', 'llama').blocks(feed=experts(4, 2, FF)),
    lambda: Model('qwen2', 'qwen2').blocks(bias=True),
    lambda: Model('qwen3', 'qwen3').blocks(qk='head'),
    lambda: Model('qwen2moe', 'qwen2moe', tied=False, expert_feed_forward_length=48, expert_shared_feed_forward_length=80).blocks(bias=True, feed=experts(4, 2, 48, 80, True)),
    lambda: Model('qwen3moe', 'qwen3moe', expert_feed_forward_length=48).blocks(qk='head', feed=experts(4, 2, 48)),
    lambda: Model('gemma', 'gemma', embedding=.4).blocks(),
    lambda: Model('gemma2', 'gemma2', embedding=.4, attention__sliding_window=WINDOW, attn_logit_softcapping=2.0, final_logit_softcapping=3.0).blocks(post=BOTH),
    lambda: Model('gemma3', 'gemma3', embedding=.4, layers=7, attention__sliding_window=WINDOW, rope__freq_base=1000000.0).blocks(post=BOTH, qk='head'),
    lambda: Model('gemma3, linear rope scaling', 'gemma3', embedding=.4, layers=7, attention__sliding_window=WINDOW, rope__freq_base=1000000.0, rope__scaling__type='linear', rope__scaling__factor=8.0).blocks(post=BOTH, qk='head'),
    lambda: Model('mistral3', 'mistral3').blocks(),
    lambda: Model('mistral3, yarn and a temperature', 'mistral3', rope__scaling__type='yarn', rope__scaling__factor=16.0, rope__scaling__original_context_length=16, rope__scaling__yarn_log_multiplier=1.0, attention__temperature_scale=0.1).blocks(),
    lambda: Model('granite', 'granite', embedding=.5, embedding_scale=6.0, residual_scale=0.4, logit_scale=2.5, attention__scale=0.11).blocks(),
    lambda: Model('granitemoe', 'granitemoe', embedding=.5, embedding_scale=6.0, residual_scale=0.4, logit_scale=2.5, attention__scale=0.11, expert_shared_feed_forward_length=80).blocks(feed=experts(4, 2, FF, 80)),
    lambda: Model('minicpm', 'minicpm', embedding=.3, embedding_scale=12.0, residual_scale=0.7, logit_scale=EMBD / 256).blocks(),      # with the keys: without them llama.cpp multiplies the logits where MiniCPM divides
    lambda: Model('internlm2', 'internlm2', tied=False).blocks(),
    lambda: Model('arcee', 'arcee').blocks(feed=lambda m, b: m.gated(b, gate=False)),
    lambda: Model('seed_oss', 'seed_oss').blocks(pre=('attn_norm', 'post_attention_norm')),
    lambda: Model('smollm3', 'smollm3', layers=5).blocks(),
    lambda: Model('olmo2', 'olmo2', tied=False).blocks(pre=(), post=BOTH, qk='all'),
    lambda: Model('olmo2, windows', 'olmo2', tied=False, layers=5, attention__sliding_window=WINDOW, rope__scaling__type='yarn', rope__scaling__factor=8.0, rope__scaling__original_context_length=32).blocks(pre=(), post=BOTH, qk='all'),
    lambda: Model('exaone4', 'exaone4', layers=5, attention__sliding_window=WINDOW).blocks(pre=(), post=BOTH, qk='head'),
    lambda: Model('glm4', 'glm4', rope__dimension_count=8).blocks(post=BOTH, bias=True, feed=lambda m, b: m.gated(b, fused=True)),
    lambda: Model('phi3', 'phi3', tied=False).blocks(fused=True, feed=lambda m, b: m.gated(b, fused=True)),
    lambda: Model('hunyuan-dense', 'hunyuan-dense').blocks(qk='head'),
    lambda: Model('nanbeige', 'nanbeige').blocks(),
    lambda: Model('nanbeige, twice through', 'nanbeige', num_loops=2).blocks(),
    lambda: Model('ernie4_5', 'ernie4_5').blocks(),
    lambda: long_rope(Model('phi3, factors for a long context', 'phi3', tied=False, rope__scaling__type='longrope', rope__scaling__attn_factor=1.19, rope__scaling__original_context_length=4)),
    lambda: long_rope(Model('phi3, factors for a short context', 'phi3', tied=False, rope__scaling__type='longrope', rope__scaling__attn_factor=1.19, rope__scaling__original_context_length=256)),
    lambda: long_rope(Model('phi3, a part of each head turns', 'phi3', tied=False, rope__dimension_count=12, rope__scaling__type='longrope', rope__scaling__attn_factor=1.19, rope__scaling__original_context_length=4)),
    lambda: Model('nanbeige, twice through without a norm between', 'nanbeige', num_loops=2, skip_loop_final_norm=True).blocks(),
    lambda: Model('gemma2, 46 blocks of the largest', 'gemma2', layers=46, heads=2, kv=1, head=16, embedding=.4, attention__sliding_window=WINDOW).blocks(post=BOTH),
    lambda: Model('qwen35', 'qwen35', rope__dimension_sections=[3, 3, 2, 0]).qwen35(),
    lambda: Model('qwen35, a block for speculation behind it', 'qwen35', layers=5, rope__dimension_sections=[3, 3, 2, 0], nextn_predict_layers=1).qwen35(behind=True),
    lambda: Model('qwen35moe', 'qwen35moe', rope__dimension_sections=[3, 3, 2, 0], expert_feed_forward_length=48, expert_shared_feed_forward_length=80).qwen35(experts(4, 2, 48, 80, True)),
    lambda: Model('lfm2', 'lfm2', kv=2).lfm2(),
    lambda: Model('lfm2, windows', 'lfm2', kv=2, attention__sliding_window=WINDOW).lfm2(),
    lambda: Model('gpt-oss', 'gpt-oss', tied=False, attention__sliding_window=WINDOW, expert_feed_forward_length=48, rope__scaling__type='yarn', rope__scaling__factor=8.0, rope__scaling__original_context_length=32).gpt_oss(),
    lambda: Model('lfm2moe', 'lfm2moe', kv=2, expert_feed_forward_length=48, expert_gating_func=2, leading_dense_block_count=1).lfm2(feed=chosen),
    lambda: Model('lfm2moe, softmax', 'lfm2moe', kv=2, expert_feed_forward_length=48, expert_gating_func=1, expert_weights_scale=1.5, leading_dense_block_count=1).lfm2(feed=chosen),
    lambda: Model('gemma4', 'gemma4', layers=6, embedding=.4, attention__sliding_window=WINDOW, rope__freq_base=1000000.0, final_logit_softcapping=3.0).gemma4(),
    lambda: Model('gemma4, experts', 'gemma4', layers=6, embedding=.4, attention__sliding_window=WINDOW, rope__freq_base=1000000.0, expert_feed_forward_length=48).gemma4(beside=True),
    lambda: Model('qwen3vl', 'qwen3vl', rope__dimension_sections=[3, 3, 2, 0], n_deepstack_layers=3).blocks(qk='head'),
    lambda: Model('qwen3vlmoe', 'qwen3vlmoe', rope__dimension_sections=[3, 3, 2, 0], n_deepstack_layers=3, expert_feed_forward_length=48).blocks(qk='head', feed=experts(4, 2, 48)),
    lambda: Model('muse-glimmer', 'muse-glimmer', layers=5, tied=False, attention__sliding_window=WINDOW, attention__layer_norm_rms_epsilon=0.05, logit_scale=0.6, final_logit_softcapping=4.0).muse(),      # the norms behind the parts have an epsilon of their own
    lambda: turned(Model('exaone4, factors of its own', 'exaone4').blocks(pre=(), post=BOTH, qk='head')),
    lambda: turned(Model('exaone4, windows and factors of its own', 'exaone4', layers=5, attention__sliding_window=WINDOW).blocks(pre=(), post=BOTH, qk='head')),
    lambda: Model('k2-horizon', 'k2-horizon', tied=False, attention__group_norm_groups=2, attention__layer_norm_rms_epsilon=0.01).k2(gate=False),
    lambda: Model('k2-horizon, gated heads and experts', 'k2-horizon', tied=False, attention__group_norm_groups=4, leading_dense_block_count=1, expert_feed_forward_length=48, expert_shared_count=1, expert_shared_feed_forward_length=80, expert_weights_norm=True, expert_weights_scale=2.5, expert_gating_func=2).k2(feed=lambda m, b: (chosen(m, b), shared(m, b, 80))),
    lambda: Model('k2-horizon, plain weights of its experts', 'k2-horizon', tied=False, leading_dense_block_count=1, expert_feed_forward_length=48).k2(feed=chosen),
    lambda: Model('inkling2', 'inkling2', layers=5).inkling(full=(1, 4), kv=[2, 4, 2, 1, 4]),
    lambda: Model('inkling2, three taps, blocks of three, scaled experts', 'inkling2', layers=4).inkling(full=(2,), kv=[1, 2, 2, 4], taps=3, block=3, rel=8, extent=64, scales=True),
    lambda: Model('inkling2_loop', 'inkling2_loop', layers=6).inkling(full=(1, 3), kv=[2, 4, 2, 4, 1, 2], loop=(2, 4, 3, 8)),
    lambda: Model('spark2_5', 'spark2_5', layers=5, tied=False, attention__sliding_window=WINDOW, attention__sliding_window_pattern=[True, True, True, False, True], rope__freq_base=50000.0, rope__freq_base_swa=1000.0, rope__dimension_count=8, rope__dimension_count_swa=HEAD).spark(),
    lambda: Model('spark2_5, one base, linear rope scaling', 'spark2_5', attention__sliding_window=WINDOW, attention__sliding_window_pattern=[False, True, False, True], rope__scaling__type='linear', rope__scaling__factor=4.0).spark(),
    lambda: Model('granitehybrid', 'granitehybrid', embedding=.5, embedding_scale=6.0, residual_scale=0.4, logit_scale=2.5, attention__scale=0.11, rope__scaling__finetuned=False).granite_h(attention=(1, 3)),
    lambda: Model('granitehybrid, experts, turned, two groups', 'granitehybrid', embedding=.5, embedding_scale=6.0, residual_scale=0.4, logit_scale=2.5, attention__scale=0.11, expert_shared_feed_forward_length=80).granite_h(attention=(2,), feed=experts(4, 2, FF, 80), groups=2, states=12),
    lambda: Model('falcon-h1', 'falcon-h1', tied=False, rope__freq_base=1000000.0).falcon_h(heads=6, states=24, norm=False),
    lambda: Model('falcon-h1, a norm over each of two groups, two taps', 'falcon-h1').falcon_h(heads=4, states=16, groups=2, taps=2),
    lambda: Model('mamba2', 'mamba2', tied=False).mamba_only(states=16),
    lambda: Model('nemotron_h', 'nemotron_h', layers=6, tied=False, attention__layer_norm_epsilon=.05).drop('attention.layer_norm_rms_epsilon').nemotron('mfamff', groups=2, states=12),
    lambda: Model('nemotron_h_moe', 'nemotron_h_moe', layers=5, attention__layer_norm_epsilon=1e-5, expert_shared_feed_forward_length=80, expert_shared_count=1, expert_weights_norm=True, expert_weights_scale=2.5).nemotron('mfafm', bare(6, 2, 48)),
    lambda: Model('nemotron_h_moe, narrow experts, other numbers in each block', 'nemotron_h_moe', layers=5, attention__layer_norm_epsilon=1e-5, expert_shared_feed_forward_length=80, expert_shared_count=1, expert_weights_norm=False, moe_latent_size=32).nemotron('fmfaf', bare([6, 0, 4, 0, 5], [2, 0, 1, 0, 3], [48, 0, 32, 0, 64], 32)),
    lambda: Model('lfm3', 'lfm3', layers=6, rope__freq_base=50000.0, rope__freq_base_swa=1000.0).lfm3(attention=(1, 3, 4), windows=(3,)),
    lambda: Model('lfm3, two taps, no norms behind, windows wherever it has heads', 'lfm3', kv=4, rope__freq_base=50000.0, rope__freq_base_swa=3000.0).lfm3(attention=(1, 2), windows=(1, 2), taps=2, behind=False),
    lambda: Model('minicpm5_moe', 'minicpm5_moe', kv=1, tied=False, leading_dense_block_count=1, expert_feed_forward_length=48, expert_shared_count=1, expert_weights_norm=True, expert_weights_scale=3.66).minicpm5(lambda m, b: (chosen(m, b), shared(m, b, 48))),
    lambda: Model('qwen2vl', 'qwen2vl', tied=False, rope__dimension_sections=[2, 3, 3, 0]).blocks(bias=True),
    lambda: Model('deepseek2', 'deepseek2', kv=1, tied=False, expert_gating_func=2, expert_weights_norm=True, expert_weights_scale=1.8).latent(lambda m, b: (chosen(m, b), shared(m, b, 48)), narrow=28),
    lambda: Model('deepseek2, wide queries, softmax, yarn', 'deepseek2', kv=1, tied=False, expert_weights_scale=1.5, rope__scaling__type='yarn', rope__scaling__factor=16.0, rope__scaling__original_context_length=16, rope__scaling__yarn_log_multiplier=0.0707).latent(experts(4, 2, 48, 48)),
    lambda: Model('deepseek2, yarn without a multiplier', 'deepseek2', kv=1, expert_gating_func=1, expert_weights_norm=True, rope__scaling__type='yarn', rope__scaling__factor=8.0, rope__scaling__original_context_length=32).latent(experts(4, 2, 48, 48), turned=12, narrow=36),
    lambda: Model('qwen3next', 'qwen3next', expert_feed_forward_length=48, expert_shared_feed_forward_length=80, rope__dimension_count=8).qwen35(experts(4, 2, 48, 80, True), form='ba'),
    lambda: Model('qwen3next, the inputs in one matrix', 'qwen3next', expert_feed_forward_length=48, expert_shared_feed_forward_length=80, full_attention_interval=4).qwen35(experts(4, 2, 48, 80, True), form='in'),
    lambda: Model('flint', 'flint', layers=5, kv=1, tied=False, leading_dense_block_count=1, expert_feed_forward_length=48, expert_shared_count=2, expert_shared_feed_forward_length=80, expert_weights_norm=True, expert_weights_scale=1.7, expert_gating_func=2,
        attention__sliding_window=WINDOW + 1, attention__sliding_window_pattern=[False, True, True, False, True], attention__rope_pattern=[False, True, False, True, True]).flint(lambda m, b: (chosen(m, b), shared(m, b, 80))),
    lambda: Model('flint, softmax, linear rope scaling', 'flint', tied=False, leading_dense_block_count=1, expert_feed_forward_length=48, expert_shared_count=1, expert_shared_feed_forward_length=48, expert_weights_norm=False, expert_gating_func=1,
        rope__scaling__type='linear', rope__scaling__factor=4.0, attention__sliding_window=WINDOW, attention__sliding_window_pattern=[False, True, True, True], attention__rope_pattern=[True, True, False, True]).flint(experts(4, 2, 48, 48)),
    lambda: Model('bailingmoe3', 'bailingmoe3', tied=False, expert_gating_func=2, expert_weights_norm=True, expert_weights_scale=2.5, kda__safe_gate=True, kda__gate_lower_bound=-5.0).key('attention.head_count_kv', [0, 0, 1, 0])
        .latent(grouped(12, 3, 4, 2, 48), narrow=28, gate=True, delta=dict(fade=(1.5, 2)), full=(2,)),
    lambda: Model('bailingmoe3, of a model that sees, two groups, slower to forget', 'bailingmoe3', layers=5, expert_gating_func=2, expert_weights_norm=False, kda__gate_lower_bound=-1.25, rope__dimension_sections=[2, 2, 2, 0]).key('attention.head_count_kv', [0, 1, 0, 0, 1])
        .latent(grouped(6, 3, 2, 1, 48), turned=12, gate=True, delta=dict(dim=12, taps=3, fade=(1.5, 2)), full=(1, 4)),
    lambda: Model('kimi-linear', 'kimi-linear', tied=False, expert_gating_func=2, expert_weights_scale=2.446).key('attention.head_count_kv', [0, 0, 1, 0]).latent(lambda m, b: (chosen(m, b), shared(m, b, 48)), delta=dict(low=16), full=(2,)),
    lambda: Model('kimi-linear, softmax, queries, keys and values in one matrix', 'kimi-linear', layers=3, tied=False, expert_gating_func=1).key('attention.head_count_kv', [1, 0, 0]).latent(lambda m, b: (chosen(m, b), shared(m, b, 48)), delta=dict(dim=20, taps=2, low=20, fused=True), full=(0,)),
    lambda: Model('hy_v3', 'hy_v3', tied=False, leading_dense_block_count=1, expert_feed_forward_length=48, expert_shared_feed_forward_length=80, expert_weights_norm=True, expert_weights_scale=2.826).blocks(qk='head', feed=lambda m, b: m.gated(b) if b == 'blk.0.' else grouped(8, 3, 0, 0, 48, 'exp_probs_b', 80)(m, b)),
    lambda: Model('hy_v3, softmax, groups', 'hy_v3', kv=4, expert_gating_func=1, expert_feed_forward_length=48, expert_shared_feed_forward_length=48).blocks(qk='head', feed=grouped(8, 2, 4, 2, 48, 'exp_probs_b')),
    lambda: Model('gemma3n', 'gemma3n', layers=22, attention__sliding_window=WINDOW, attention__sliding_window_pattern=[l % 5 != 4 and l != 21 for l in range(22)], rope__freq_base=50000.0).gemma3n(),
    lambda: Model('dory2', 'dory2', layers=8, tied=False).dory('M-*M-*M-', 2, 4, 2),
    lambda: Model('dory2, four passes', 'dory2', layers=7, tied=False).dory('M-M*-M-', 2, 3, 4),
    lambda: Model('dory2, one pass, one step a token', 'dory2', layers=6, tied=False).dory('M-M*-M', 1, 4, 1, steps=1, k_heads=1, value=16),
    lambda: Model('dory2, three passes that share their keys and values, no adapters and no mixing', 'dory2', layers=7, tied=False).dory('*-M*-M-', 2, 3, 3, steps=2, taps=3, rank=0, mixing=False, mode='last_loop'),
]


def write(path, case, m):
    out = bytearray(b'GGUF' + struct.pack('<IQQ', 3, len(m.tensors), 0)); count = 0
    text = lambda s: struct.pack('<Q', len(s.encode())) + s.encode()
    def value(v):
        if isinstance(v, list) and isinstance(v[0], float): return struct.pack('<IIQ', 9, 6, len(v)) + struct.pack(f'<{len(v)}f', *v)
        if isinstance(v, list) and isinstance(v[0], str): return struct.pack('<IIQ', 9, 8, len(v)) + b''.join(map(text, v))
        return struct.pack('<IIQ', 9, 5, len(v)) + struct.pack(f'<{len(v)}i', *v) if isinstance(v, list) and not isinstance(v[0], bool) else struct.pack('<IIQ', 9, 7, len(v)) + bytes(v) if isinstance(v, list) else struct.pack('<I?', 7, v) if isinstance(v, bool) else struct.pack('<II', 4, v) if isinstance(v, int) else struct.pack('<If', 6, v) if isinstance(v, float) else struct.pack('<I', 8) + text(v)
    def key(k, raw): nonlocal count; out.extend(text(k) + raw); count += 1
    key('general.architecture', value(m.kind)); key('general.name', value(m.name))
    for k, v in m.meta.items(): key(k, value(v))
    key('tokenizer.ggml.model', value('gemma4' if m.kind == 'gemma4' else 'llama')); tokens = ['<unk>', '<s>', '</s>'] + [chr(0x4e00 + i) for i in range(VOCAB - 4)] + ['<|endoftext|>']      # the last one: llama.cpp looks it up for phi3
    key('tokenizer.ggml.tokens', struct.pack('<IIQ', 9, 8, VOCAB) + b''.join(map(text, tokens))); key('tokenizer.ggml.scores', struct.pack('<IIQ', 9, 6, VOCAB) + struct.pack(f'<{VOCAB}f', *[-i for i in range(VOCAB)]))
    key('tokenizer.ggml.token_type', struct.pack('<IIQ', 9, 5, VOCAB) + struct.pack(f'<{VOCAB}i', 2, 3, 3, *[1] * (VOCAB - 4), 3))
    if m.kind == 'gemma4': key('tokenizer.ggml.merges', struct.pack('<IIQ', 9, 8, 1) + text(tokens[3] + ' ' + tokens[4]))      # it is not read as text here, but llama.cpp asks for the merges
    for n, i in (('unknown', 0), ('bos', 1), ('eos', 2)): key(f'tokenizer.ggml.{n}_token_id', value(i))
    data = bytearray()
    for i, (name, ne, center, spread) in enumerate(m.tensors):
        out += text(name) + struct.pack('<I', len(ne)) + struct.pack(f'<{len(ne)}Q', *ne) + struct.pack('<IQ', 0, len(data)); data += values(case, i, math.prod(ne), center, spread).tobytes(); data += bytes(-len(data) % 32)
    out[16:24] = struct.pack('<Q', count); out += bytes(-len(out) % 32); open(path, 'wb').write(out + data)


def llama(server, path, port):
    log = open(path + '.log', 'w'); p = subprocess.Popen([server, '-m', path, '--port', str(port), '--device', 'none', '-ngl', '0', '-c', '256', '-np', '1', '-t', '1', '-tb', '1', '-ctk', 'f32', '-ctv', 'f32', '-fa', 'off', '--no-warmup', '--no-webui'], stdout=log, stderr=log)
    try:
        for _ in range(200):
            if p.poll() is not None: raise RuntimeError(open(path + '.log', errors='replace').read()[-900:])
            try: urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2); break
            except OSError: time.sleep(.1)
        def ask(prompt):
            body = {'prompt': prompt, 'n_predict': STEPS, 'temperature': 0, 'n_probs': VOCAB, 'cache_prompt': False, 'logit_bias': [[2, False], [VOCAB - 1, False]], 'return_tokens': True}
            r = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion', json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=60)); rows = []
            for s in r['completion_probabilities']:
                row = [None] * VOCAB
                for t in s['top_logprobs']: row[t['id']] = round(t['logprob'], 5)
                rows.append({'token': s['id'], 'logprobs': row})
            return rows
        return [{'prompt': x, 'steps': ask(x)} for x in (SHORT, LONG)]
    finally: p.kill(); p.wait(); log.close()


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--server', required=True); a.add_argument('--out', required=True); a.add_argument('--only'); a.add_argument('--keep'); a.add_argument('--port', type=int, default=8911); a = a.parse_args()
    folder = a.keep or tempfile.mkdtemp(); os.makedirs(folder, exist_ok=True); made, refused = [], []
    version = subprocess.run([a.server, '--version'], capture_output=True, text=True); version = (version.stdout + version.stderr).strip().splitlines()
    for case, make in enumerate(CASES, 1):
        m = make()
        if a.only and m.name not in a.only.split(';'): continue
        path = os.path.join(folder, f'kind-{case}.gguf'); write(path, case, m)
        try: runs = llama(a.server, path, a.port + case)
        except Exception as e: refused.append(m.name); print('REFUSED', m.name, str(e)[-600:]); continue
        finite = [v for r in runs for s in r['steps'] for v in s['logprobs'] if v is not None]
        print(f"{m.name}: tokens {[[s['token'] for s in r['steps']] for r in runs]}, {len(finite)} values from {min(finite):.2f} to {max(finite):.2f}")
        # llama-server reads the last four tokens of a prompt by themselves when the model has a running state. That changes nothing, but where passes share a store of keys and values: there the test has to cut at the same place
        cut = {'cut': 4} if m.meta.get('dory2.recurrent_kv_cache_mode') == 'last_loop' else {}
        made.append({'case': case, **cut, 'name': m.name, 'kind': m.kind, 'meta': m.meta, 'tensors': m.tensors, 'runs': runs})
        if not a.keep: os.remove(path)
    json.dump({'made_by': 'tools/gguf-kinds/make_kind_models.py', 'llama_cpp': next((v for v in version if v.startswith('version')), '?'), 'vocab': VOCAB, 'cases': made}, open(a.out, 'w', newline='\n'), separators=(',', ':'))
    print(f'{len(made)} models, {len(refused)} refused: {refused}; {os.path.getsize(a.out)} bytes')
