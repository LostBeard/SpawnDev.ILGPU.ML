"""Small vision towers (GGUF files of the architecture "clip") with random weights, and what the original computes with them.

  python make_vision_models.py --out <gguf-vision.json> [--kinds <gguf-kinds.json>] [--server <llama-server>] [--keep <dir>] [--only name;name]

Every tower is described by its header keys and tensors; the weights are not in the file: both sides compute them from the case's number, the tensor's place and the value's place, as in make_kind_models.py. A picture is given the same
way. The numbers are the original's (Hugging Face transformers, Apache-2.0, in double precision): the rows a tower gives for a picture, and the log-probabilities of a small language model with the picture in its prompt.
--kinds checks the language model's weights in transformers against llama.cpp's numbers for the same kind without pictures.
Plan: Plans/gguf-vision-towers-2026-12-26.md. Needs torch, torchvision and transformers.
"""
import argparse, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_kind_models as kinds
from make_kind_models import Model, values, VOCAB

FIRST = 3000        # towers are cases 3000.. of values(), pictures 3500..


class Tower:
    """A small tower: keys and tensors in the order they are added."""
    def __init__(self, name, projector, width=32, heads=2, inner=48, blocks=2, patch=4, out=64, **keys):
        self.name, self.projector, self.width, self.heads, self.head, self.inner, self.blocks, self.patch, self.out = name, projector, width, heads, width // heads if heads else 0, inner, blocks, patch, out; self.keys, self.tensors = {}, []
        for k, v in (('projector_type', projector), ('embedding_length', width), ('attention.head_count', heads), ('feed_forward_length', inner), ('block_count', blocks), ('patch_size', patch), ('image_size', 224), ('projection_dim', out),
                     ('attention.layer_norm_epsilon', 1e-6)): self.keys[f'clip.vision.{k}'] = v
        for k, v in keys.items(): self.keys['clip.vision.' + k.replace('__', '.')] = v

    def add(self, name, ne, center, spread): self.tensors.append([name, ne, center, round(spread, 4)]); return self
    def norm(self, name, size=None): return self.add(name + '.weight', [size or self.width], 1, .8)
    def linear(self, name, a, b, limits=False, gain=1.5):
        self.add(name + '.weight', [a, b], 0, gain * math.sqrt(12 / a))
        if limits:
            for side, at in (('input', 1.6), ('output', 2.2)): self.add(f'{name}.{side}_max', [1], at, .4); self.add(f'{name}.{side}_min', [1], -at, .4)
        return self

    def gemma4v(self, merge=3, places=48, limits=True, standard=False):
        self.keys['clip.vision.image_mean'], self.keys['clip.vision.image_std'] = [0.0] * 3, [1.0] * 3; self.merge, self.places, self.limits, self.standard = merge, places, limits, standard
        if merge != 3: self.keys['clip.vision.projector.scale_factor'] = merge
        self.add('v.patch_embd.weight', [self.patch, self.patch, 3, self.width], 0, 1.5 * math.sqrt(12 / (3 * self.patch ** 2))); self.add('v.position_embd.weight', [self.width, places, 2], 0, 1.5)
        for b in range(self.blocks):
            p = f'v.blk.{b}.'; self.norm(p + 'ln1')
            for c in 'qkv': self.linear(p + 'attn_' + c, self.width, self.width, limits)
            self.norm(p + 'attn_q_norm', self.head); self.norm(p + 'attn_k_norm', self.head); self.linear(p + 'attn_out', self.width, self.width, limits); self.norm(p + 'attn_post_norm'); self.norm(p + 'ln2')
            self.linear(p + 'ffn_gate', self.width, self.inner, limits); self.linear(p + 'ffn_up', self.width, self.inner, limits); self.linear(p + 'ffn_down', self.inner, self.width, limits); self.norm(p + 'ffn_post_norm')
        if standard: self.add('v.std_bias', [self.width], 0, 3); self.add('v.std_scale', [self.width], .4, .4)
        return self.linear('mm.input_projection', self.width, self.out)

    def gemma4uv(self, merge=3, places=48):
        self.keys['clip.vision.image_mean'], self.keys['clip.vision.image_std'] = [0.0] * 3, [1.0] * 3; self.merge, self.places, self.limits, self.standard = merge, places, False, False; pixels = 3 * (self.patch * merge) ** 2
        self.add('v.patch_embd.weight', [pixels, self.width], 0, 1.5 * math.sqrt(12 / pixels)); self.add('v.patch_embd.bias', [self.width], 0, 1); self.add('v.position_embd.weight', [self.width, places, 2], 0, 1.5)
        for i, size in ((1, pixels), (2, self.width), (3, self.width)): self.norm(f'v.patch_norm.{i}', size); self.add(f'v.patch_norm.{i}.bias', [size], 0, .6)
        return self.linear('mm.input_projection', self.width, self.out)

    def norms(self, name): self.norm(name); return self.add(name + '.bias', [self.width], 0, .6)
    def both(self, name, a, b): self.linear(name, a, b); return self.add(name + '.bias', [b], 0, .6)

    def inkling2v(self, merge=2, side=5, offsets=False):
        self.keys['clip.vision.image_mean'], self.keys['clip.vision.image_std'] = [.5] * 3, [.5] * 3; self.merge, self.side, self.offsets, self.hidden = merge, side, offsets, 40; self.keys['clip.vision.spatial_merge_size'] = merge; self.keys['clip.vision.attention.layer_norm_epsilon'] = 1e-5
        self.add('v.patch_embd.weight', [self.patch, self.patch, 3, self.width], 0, 1.5 * math.sqrt(12 / (3 * self.patch ** 2))); self.add('v.position_embd.weight', [self.width, side * side], 0, 1.5)
        self.add('v.class_embd', [self.width], 0, 1.5); self.add('v.class_position_embd.weight', [self.width], 0, 1.5); self.norms('v.pre_ln')
        for b in range(self.blocks):
            p = f'v.blk.{b}.'; self.norms(p + 'ln1'); self.norms(p + 'ln2')
            for c in ('q', 'k', 'v', 'out'): self.both(p + 'attn_' + c, self.width, self.width)
            self.both(p + 'ffn_up', self.width, self.inner); self.both(p + 'ffn_down', self.inner, self.width); self.add(p + 'ls1.weight', [self.width], .5, .8); self.add(p + 'ls2.weight', [self.width], .5, .8)
        put = self.both if offsets else self.linear; put('mm.1', merge * merge * self.width, self.hidden); put('mm.2', self.hidden, self.out); return self

    def muse(self, side=4):
        self.keys['clip.vision.image_mean'], self.keys['clip.vision.image_std'] = [.5] * 3, [.5] * 3; self.merge, self.side, self.hidden = 2, side, 40; self.keys['clip.vision.spatial_merge_size'] = 2; self.keys['clip.vision.attention.layer_norm_epsilon'] = 1e-5
        for half in ('', '.1'): self.add('v.patch_embd.weight' + half, [self.patch, self.patch, 3, self.width], 0, math.sqrt(12 / (3 * self.patch ** 2)))
        self.add('v.position_embd.weight', [self.width, side * side], 0, 1.5); self.norms('v.pre_ln')
        for b in range(self.blocks):
            p = f'v.blk.{b}.'; self.norms(p + 'ln1'); self.norms(p + 'ln2')
            for c in ('q', 'k', 'v', 'out'): self.both(p + 'attn_' + c, self.width, self.width)
            self.both(p + 'ffn_up', self.width, self.inner); self.both(p + 'ffn_down', self.inner, self.width)
        self.norms('v.post_ln'); self.linear('mm.0', 4 * self.width, self.hidden); self.linear('mm.1', self.hidden, self.hidden); return self.linear('mm.2', self.hidden, self.out)

    def pixtral(self, merge=2, offsets=False):
        self.keys['clip.vision.image_mean'], self.keys['clip.vision.image_std'] = [.48, .46, .41], [.27, .26, .28]; self.merge, self.offsets = merge, offsets; self.keys['clip.use_silu'] = True; self.keys['clip.vision.attention.layer_norm_epsilon'] = 1e-5
        if merge > 1: self.keys['clip.vision.spatial_merge_size'] = merge
        self.add('v.patch_embd.weight', [self.patch, self.patch, 3, self.width], 0, 1.5 * math.sqrt(12 / (3 * self.patch ** 2))); self.norm('v.pre_ln')
        for b in range(self.blocks):
            p = f'v.blk.{b}.'; self.norm(p + 'ln1'); self.norm(p + 'ln2')
            for c in ('q', 'k', 'v', 'out'): self.linear(p + 'attn_' + c, self.width, self.width)
            self.linear(p + 'ffn_gate', self.width, self.inner); self.linear(p + 'ffn_up', self.width, self.inner); self.linear(p + 'ffn_down', self.inner, self.width)
        if merge > 1: self.norm('mm.input_norm'); self.linear('mm.patch_merger', merge * merge * self.width, self.width)
        put = self.both if offsets else self.linear; put('mm.1', self.width, self.out); put('mm.2', self.out, self.out); return self.add('v.token_embd.img_break', [self.out], 0, 1.2)

    def qwen(self, side=5, inner=(), every=0):
        """Qwen3-VL with the blocks 'inner' giving rows of their own, or (every > 0) Qwen2.5-VL, whose every-th blocks see the whole picture."""
        self.keys['clip.vision.image_mean'], self.keys['clip.vision.image_std'] = [.5] * 3, [.5] * 3; self.merge, self.side, self.inside, self.every = 2, side, inner, every; self.keys['clip.vision.spatial_merge_size'] = 2; norm = self.norm if every else self.norms
        for half in ('', '.1'): self.add('v.patch_embd.weight' + half, [self.patch, self.patch, 3, self.width], 0, math.sqrt(12 / (3 * self.patch ** 2)))
        if every: self.keys['clip.vision.n_wa_pattern'] = every; self.keys['clip.use_silu'] = True
        else: self.keys['clip.use_gelu'] = True; self.add('v.patch_embd.bias', [self.width], 0, .6); self.add('v.position_embd.weight', [self.width, side * side], 0, 1.5)
        for b in range(self.blocks):
            p = f'v.blk.{b}.'; norm(p + 'ln1'); norm(p + 'ln2'); self.both(p + 'attn_out', self.width, self.width)
            if every:
                for c in 'qkv': self.both(p + 'attn_' + c, self.width, self.width)
                self.both(p + 'ffn_gate', self.width, self.inner)
            else: self.both(p + 'attn_qkv', self.width, 3 * self.width)
            self.both(p + 'ffn_up', self.width, self.inner); self.both(p + 'ffn_down', self.inner, self.width)
            if b in inner: d = f'v.deepstack.{b}.'; self.norm(d + 'norm', 4 * self.width); self.add(d + 'norm.bias', [4 * self.width], 0, .6); self.both(d + 'fc1', 4 * self.width, 4 * self.width); self.both(d + 'fc2', 4 * self.width, self.out)
        norm('v.post_ln'); self.both('mm.0', 4 * self.width, 4 * self.width); return self.both('mm.2', 4 * self.width, self.out)

    def gemma3(self, side=20):
        self.keys['clip.vision.image_mean'], self.keys['clip.vision.image_std'] = [.5] * 3, [.5] * 3; self.merge, self.side = 4, side; self.keys['clip.vision.image_size'] = side * self.patch; self.keys['clip.use_gelu'] = True
        self.add('v.patch_embd.weight', [self.patch, self.patch, 3, self.width], 0, 1.5 * math.sqrt(12 / (3 * self.patch ** 2))); self.add('v.patch_embd.bias', [self.width], 0, .6); self.add('v.position_embd.weight', [self.width, side * side], 0, 1.5)
        for b in range(self.blocks):
            p = f'v.blk.{b}.'; self.norms(p + 'ln1'); self.norms(p + 'ln2')
            for c in ('q', 'k', 'v', 'out'): self.both(p + 'attn_' + c, self.width, self.width)
            self.both(p + 'ffn_down', self.width, self.inner); self.both(p + 'ffn_up', self.inner, self.width)         # the real files have the two names the other way round
        self.norms('v.post_ln'); self.norm('mm.soft_emb_norm'); return self.add('mm.input_projection.weight', [self.out, self.width], 0, 1.5 * math.sqrt(12 / self.width))


def gemma4e():
    """Gemma 4 with embeddings of its own for every block (E2B, E4B): windows in every block but each third one."""
    m = Model('gemma4 with pictures, embeddings for each block', 'gemma4', layers=6, embedding=.4, attention__sliding_window=kinds.WINDOW, rope__freq_base=1000000.0, final_logit_softcapping=3.0).gemma4(); n = 8
    m.key('embedding_length_per_layer_input', n); m.add('per_layer_token_embd.weight', [n * m.layers, VOCAB], 0, 1); m.linear('per_layer_model_proj', m.embd, n * m.layers); m.norm('per_layer_proj_norm', n)
    for l in range(m.layers): b = f'blk.{l}.'; m.linear(b + 'inp_gate', m.embd, n); m.linear(b + 'proj', n, m.embd); m.norm(b + 'post_norm')
    return m


CASES = [
    lambda: Tower('gemma4v, matrices with limits', 'gemma4v').gemma4v(),
    lambda: Tower('gemma4v, its rows moved and scaled, blocks of 2 x 2', 'gemma4v', width=48, heads=4, blocks=3).gemma4v(merge=2, limits=False, standard=True),
    lambda: Tower('gemma4uv, no blocks', 'gemma4uv', heads=0, inner=0, blocks=0).gemma4uv(),
    lambda: Tower('inkling2v', 'inkling2v', blocks=3).inkling2v(),
    lambda: Tower('inkling2v, offsets in the projection, squares of 3 x 3', 'inkling2v', width=48, heads=3).inkling2v(merge=3, side=7, offsets=True),
    lambda: Tower('muse-glimmer-1.5', 'muse-glimmer-1.5', blocks=5).muse(),      # windows in blocks 0 to 2
    lambda: Tower('muse-glimmer 1.0', 'muse-glimmer', width=48, heads=3, blocks=2).muse(side=5),
    lambda: Tower('pixtral, squares of 2 x 2', 'pixtral', blocks=3).pixtral(),
    lambda: Tower('pixtral 12B, a row for each patch', 'pixtral', width=48, heads=3).pixtral(merge=1, offsets=True),
    lambda: Tower('qwen3vl, rows for the first blocks', 'qwen3vl_merger', blocks=3).qwen(inner=(0, 2)),
    lambda: Tower('qwen2.5vl', 'qwen2.5vl_merger', blocks=4).qwen(every=3),
    lambda: Tower('gemma3', 'gemma3').gemma3(),
]
# language models with a picture in the prompt: the model, its tower, whether a picture's tokens see each other, columns and rows of the picture's tokens
TALKS = [
    (gemma4e, 0, False, (5, 4)),
    (lambda: Model('gemma4 with pictures that see all of themselves', 'gemma4', layers=6, heads=3, kv=1, head=8, embedding=.4, attention__sliding_window=kinds.WINDOW, rope__freq_base=1000000.0).gemma4(), 0, True, (5, 4)),        # 20 tokens, more than the window of 16
]
# the same with a token between two lines of the picture and another one behind it: Mistral's models. The first number is the tower
LINES = [(lambda: Model('llama with pictures in lines', 'llama').blocks(), 7, (5, 4))]
BETWEEN, BEHIND = 90, 89
# models that are whole in transformers: the language model, its kind without pictures in gguf-kinds.json, the tower, whether a picture's tokens see each other, columns and rows of its tokens
WHOLE = [
    (lambda: Model('qwen3vl with pictures', 'qwen3vl', rope__dimension_sections=[3, 3, 2, 0], n_deepstack_layers=2).blocks(qk='head'), 'qwen3vl', 9, False, (5, 4)),
    (lambda: Model('qwen2.5vl with pictures', 'qwen2vl', tied=False, rope__dimension_sections=[2, 3, 3, 0]).blocks(bias=True), 'qwen2vl', 10, False, (5, 4)),
    (lambda: Model('gemma3 with pictures', 'gemma3', embedding=.4, layers=7, attention__sliding_window=kinds.WINDOW, rope__freq_base=1000000.0).blocks(post=kinds.BOTH, qk='head'), 'gemma3', 11, True, (5, 5)),      # 25 tokens, more than the window of 16
]
PICTURE_TOKEN, HEAD, TAIL, STEPS = 94, [5, 17, 80, 33], [9, 41, 22, 60, 7], [13, 71, 36]


def picture(number, width, height): return np.minimum(255, values(3500 + number, 0, 3 * width * height, .5, 1.0) * 256).astype(np.uint8).reshape(height, width, 3)
def weights(case, tensors): return {name: values(case, i, math.prod(ne), center, spread).reshape(ne[::-1]) for i, (name, ne, center, spread) in enumerate(tensors)}


# --- Gemma 4 in transformers
def gemma4_config(tower, model, both):
    from transformers import Gemma4Config, Gemma4TextConfig, Gemma4VisionConfig
    vision = Gemma4VisionConfig(hidden_size=tower.width, intermediate_size=tower.inner, num_hidden_layers=tower.blocks, num_attention_heads=tower.heads, num_key_value_heads=tower.heads, head_dim=tower.head, pooling_kernel_size=tower.merge,
                                patch_size=tower.patch, position_embedding_size=tower.places, use_clipped_linears=tower.limits, standardize=tower.standard)
    m = {k.split('.', 1)[1]: v for k, v in model.meta.items()}; kinds_of = ['sliding_attention' if w else 'full_attention' for w in m['attention.sliding_window_pattern']]
    text = Gemma4TextConfig(vocab_size=VOCAB, hidden_size=model.embd, intermediate_size=model.ff, num_hidden_layers=model.layers, num_attention_heads=model.heads, num_key_value_heads=model.kv, head_dim=m['attention.key_length_swa'],
                            global_head_dim=m['attention.key_length'], rms_norm_eps=m['attention.layer_norm_rms_epsilon'], sliding_window=m['attention.sliding_window'], layer_types=kinds_of, final_logit_softcapping=m.get('final_logit_softcapping', 30.0),
                            rope_parameters={'sliding_attention': {'rope_type': 'default', 'rope_theta': m['rope.freq_base_swa']}, 'full_attention': {'rope_type': 'default', 'rope_theta': m['rope.freq_base']}},
                            vocab_size_per_layer_input=VOCAB, hidden_size_per_layer_input=m['embedding_length_per_layer_input'], num_kv_shared_layers=0, use_bidirectional_attention='vision' if both else None, pad_token_id=0, eos_token_id=2, bos_token_id=1)
    return Gemma4Config(text_config=text, vision_config=vision, audio_config=None, image_token_id=PICTURE_TOKEN, boi_token_id=91, eoi_token_id=92, tie_word_embeddings=True)


def gemma4_names(tower, model, tower_weights, model_weights):
    """The state of transformers' Gemma4ForConditionalGeneration from the tensors of both files."""
    state = {}; block = {'attn_norm': 'input_layernorm', 'post_attention_norm': 'post_attention_layernorm', 'ffn_norm': 'pre_feedforward_layernorm', 'post_ffw_norm': 'post_feedforward_layernorm', 'attn_q': 'self_attn.q_proj', 'attn_k': 'self_attn.k_proj',
        'attn_v': 'self_attn.v_proj', 'attn_output': 'self_attn.o_proj', 'attn_q_norm': 'self_attn.q_norm', 'attn_k_norm': 'self_attn.k_norm', 'ffn_gate': 'mlp.gate_proj', 'ffn_up': 'mlp.up_proj', 'ffn_down': 'mlp.down_proj', 'inp_gate': 'per_layer_input_gate',
        'proj': 'per_layer_projection', 'post_norm': 'post_per_layer_input_norm'}
    top = {'token_embd': 'embed_tokens', 'output_norm': 'norm', 'per_layer_token_embd': 'embed_tokens_per_layer', 'per_layer_model_proj': 'per_layer_model_projection', 'per_layer_proj_norm': 'per_layer_projection_norm'}
    for name, w in model_weights.items():
        base = name.removesuffix('.weight'); t = 'model.language_model.'
        if base == 'rope_freqs': continue
        if not base.startswith('blk.'): state[f'{t}{top[base]}.weight'] = w; continue
        _, l, part = base.split('.'); state[f'{t}layers.{l}.' + ('layer_scalar' if part == 'layer_output_scale' else block[part] + '.weight')] = w
    sight = {'ln1': 'input_layernorm', 'ln2': 'pre_feedforward_layernorm', 'attn_post_norm': 'post_attention_layernorm', 'ffn_post_norm': 'post_feedforward_layernorm', 'attn_q': 'self_attn.q_proj', 'attn_k': 'self_attn.k_proj', 'attn_v': 'self_attn.v_proj',
        'attn_out': 'self_attn.o_proj', 'attn_q_norm': 'self_attn.q_norm', 'attn_k_norm': 'self_attn.k_norm', 'ffn_gate': 'mlp.gate_proj', 'ffn_up': 'mlp.up_proj', 'ffn_down': 'mlp.down_proj'}
    for name, w in tower_weights.items():
        t = 'model.vision_tower.'
        if name == 'v.patch_embd.weight': state[t + 'patch_embedder.input_proj.weight'] = w.transpose(0, 2, 3, 1).reshape(w.shape[0], -1); continue      # channel, row, column in the file; row, column, channel in the original
        if name == 'v.position_embd.weight': state[t + 'patch_embedder.position_embedding_table'] = w; continue
        if name == 'mm.input_projection.weight': state['model.embed_vision.embedding_projection.weight'] = w; continue
        if name in ('v.std_bias', 'v.std_scale'): state[t + name[2:]] = w; continue
        _, _, b, part, last = name.split('.'); inner = sight[part]; state[f'{t}encoder.layers.{b}.{inner}.' + ('linear.weight' if last == 'weight' and 'proj' in inner else last)] = w if last == 'weight' else w.reshape(())
    return state


def gemma4(tower, model, tower_case, model_case, both):
    import torch; from transformers import Gemma4ForConditionalGeneration
    config = gemma4_config(tower, model, both); config._attn_implementation = 'eager'; net = Gemma4ForConditionalGeneration(config).double().eval(); model_weights = weights(model_case, model.tensors)
    state = {k: torch.tensor(np.array(v, dtype=np.float64)) for k, v in gemma4_names(tower, model, weights(tower_case, tower.tensors), model_weights).items()}
    missing, unexpected = net.load_state_dict(state, strict=False); missing = [m for m in missing if 'lm_head' not in m]
    if missing or unexpected: raise SystemExit(f'{tower.name} / {model.name}: missing {missing[:9]}, unexpected {unexpected[:9]}')
    net.tie_weights(); turns = net.model.language_model.rotary_emb; dim = next(v for k, v in model.meta.items() if k.endswith('attention.key_length')); base = next(v for k, v in model.meta.items() if k.endswith('rope.freq_base'))
    turns.full_attention_inv_freq = torch.tensor(1.0 / base ** (np.arange(0, dim, 2) / dim) / model_weights['rope_freqs.weight'].astype(np.float64)); return net


def gemma4_patches(tower, pixels):
    """transformers' patches of a picture whose sides are whole blocks, and their places: (column, row)."""
    import torch; from transformers.models.gemma4.image_processing_gemma4 import convert_image_to_patches
    p = tower.patch; image = torch.tensor(pixels).permute(2, 0, 1).double() / 255; rows, columns = image.shape[1] // p, image.shape[2] // p
    grid = torch.stack(torch.meshgrid(torch.arange(columns), torch.arange(rows), indexing='xy'), dim=-1).reshape(-1, 2); return convert_image_to_patches(image, p)[None], grid[None]


class Gemma4:
    """What the original makes of a picture whose sides are whole blocks, with a tower and without."""
    def __init__(self, tower, case, plain): self.tower, self.net = tower, gemma4(tower, plain, case, 1, False) if tower.projector == 'gemma4v' else self.unified(tower, weights(case, tower.tensors))

    @staticmethod
    def unified(t, w):
        import torch; from transformers.models.gemma4_unified import modeling_gemma4_unified as m, configuration_gemma4_unified as c; side = t.patch * t.merge
        net = m.Gemma4UnifiedVisionEmbedder(c.Gemma4UnifiedVisionConfig(patch_size=t.patch, pooling_kernel_size=t.merge, mm_embed_dim=t.width, mm_posemb_size=t.places, output_proj_dims=t.width), c.Gemma4UnifiedTextConfig(hidden_size=t.out)).double().eval()
        i = np.arange(3 * side * side); at = i % (side * side) // side * side * 3 + i % side * 3 + i // (side * side)       # the file counts channel, row, column; the original row, column, channel
        def original(x): y = np.empty_like(x); y[..., at] = x; return y
        state = {'patch_ln1.weight': original(w['v.patch_norm.1.weight']), 'patch_ln1.bias': original(w['v.patch_norm.1.bias']), 'patch_dense.weight': original(w['v.patch_embd.weight']), 'patch_dense.bias': w['v.patch_embd.bias'],
                 'patch_ln2.weight': w['v.patch_norm.2.weight'], 'patch_ln2.bias': w['v.patch_norm.2.bias'], 'pos_norm.weight': w['v.patch_norm.3.weight'], 'pos_norm.bias': w['v.patch_norm.3.bias'],
                 'pos_embedding': w['v.position_embd.weight'].transpose(1, 0, 2), 'multimodal_embedder.embedding_projection.weight': w['mm.input_projection.weight']}
        net.load_state_dict({k: torch.tensor(np.array(v, dtype=np.float64)) for k, v in state.items()}); return net

    def rows(self, pixels):
        t = self.tower; patches, places = gemma4_patches(t, pixels)
        if t.projector == 'gemma4v': return self.net.model.get_image_features(patches, places, return_dict=True).pooler_output[0].detach().numpy()
        from transformers.models.gemma4_unified.image_processing_gemma4_unified import patches_merge
        return self.net(*patches_merge(patches, places, patches.shape[1] // t.merge ** 2), return_dict=True).pooler_output[0].detach().numpy()


class Inkling2:
    """Inkling 2's tower and image processor in transformers."""
    def __init__(self, t, case, plain):
        import torch; from transformers.models.inkling2 import modeling_inkling2 as m, configuration_inkling2 as c, image_processing_inkling2 as p; self.tower = t; w = weights(case, t.tensors)
        config = c.Inkling2VisionConfig(hidden_size=t.width, intermediate_size=t.inner, num_hidden_layers=t.blocks, num_attention_heads=t.heads, patch_size=t.patch, spatial_merge_size=t.merge, posemb_grid_size=t.side, projection_hidden_dim=t.hidden, projector_bias=t.offsets,
                                        text_hidden_size=t.out, rope_parameters={'rope_type': 'axial', 'rope_theta': 10000.0}); config._attn_implementation = 'eager'; self.net = m.Inkling2VisionModel(config).double().eval()
        names = {'v.position_embd': 'embeddings.position_embedding', 'v.pre_ln': 'pre_layernorm', 'mm.1': 'merger.linear_1', 'mm.2': 'merger.linear_2'}
        block = {'ln1': 'layernorm_before', 'ln2': 'layernorm_after', 'attn_q': 'self_attn.q_proj', 'attn_k': 'self_attn.k_proj', 'attn_v': 'self_attn.v_proj', 'attn_out': 'self_attn.out_proj', 'ffn_up': 'mlp.fc1', 'ffn_down': 'mlp.fc2'}; state = {}
        for name, x in w.items():
            if name == 'v.patch_embd.weight': state['embeddings.patch_embedding.weight'] = x.transpose(0, 2, 3, 1).reshape(x.shape[0], -1); continue
            if name == 'v.class_embd': state['embeddings.class_embedding'] = x; continue
            if name == 'v.class_position_embd.weight': state['embeddings.cls_position_embedding'] = x; continue
            base, last = name.rsplit('.', 1)
            if base in names: state[f'{names[base]}.{last}'] = x; continue
            _, _, b, part = base.split('.'); state[f'layers.{b}.' + (f'lambda_{part[2]}' if part.startswith('ls') else f'{block[part]}.{last}')] = x
        self.net.load_state_dict({k: torch.tensor(np.array(v, dtype=np.float64)) for k, v in state.items()}); self.processor = p.Inkling2ImageProcessor(size={'height': t.patch * t.merge, 'width': t.patch * t.merge})

    def rows(self, pixels):
        """Of a picture of any size, RGB or RGBA."""
        from PIL import Image; seen = self.processor(images=[Image.fromarray(pixels)], return_tensors='pt'); out = self.net(seen['pixel_values'].double(), seen['image_grid_thw']).pooler_output.detach().numpy(); return out, seen['image_grid_thw'][0].tolist()


class Muse:
    """Muse Glimmer's tower, projection and image processor in transformers."""
    def __init__(self, t, case):
        import torch; from transformers.models.muse_glimmer import modeling_muse_glimmer as m, configuration_muse_glimmer as c, image_processing_muse_glimmer as p; self.tower, self.module = t, m; w = weights(case, t.tensors)
        sight = c.MuseGlimmerVisionConfig(hidden_size=t.width, intermediate_size=t.inner, num_hidden_layers=t.blocks, num_attention_heads=t.heads, patch_size=t.patch, pos_emb_height=t.side, pos_emb_width=t.side, max_position_embeddings=t.side ** 2)
        sight._attn_implementation = 'eager'; self.net = m.MuseGlimmerVisionModel(sight).double().eval(); print(t.name, sight.layer_types)
        self.adapter = m.MuseGlimmerVisionAdapter(c.MuseGlimmerConfig(vision_config=sight, out_hidden_size=4 * t.width, projector_hidden_size=t.hidden)).double(); self.projection = torch.nn.Linear(t.hidden, t.out, bias=False).double()
        names = {'v.position_embd': 'patch_embedder.position_embedding_table', 'v.pre_ln': 'ln_pre', 'v.post_ln': 'ln_post'}; state = {}
        block = {'ln1': 'norm1', 'ln2': 'norm2', 'attn_q': 'attn.q_proj', 'attn_k': 'attn.k_proj', 'attn_v': 'attn.v_proj', 'attn_out': 'attn.proj', 'ffn_up': 'mlp.fc1', 'ffn_down': 'mlp.fc2'}
        state['patch_embedder.patch_embedding.weight'] = np.concatenate([w.pop('v.patch_embd.weight').reshape(t.width, -1), w.pop('v.patch_embd.weight.1').reshape(t.width, -1)], axis=1)
        projection = [w.pop(f'mm.{i}.weight') for i in range(3)]
        for name, x in w.items():
            base, last = name.rsplit('.', 1)
            if base in names: state[f'{names[base]}.{last}'] = x; continue
            _, _, b, part = base.split('.')
            if part in ('attn_q', 'attn_k'): x = x.reshape(t.heads, t.head // 2, 2, *x.shape[1:]).swapaxes(1, 2).reshape(x.shape)      # the values that turn together: neighbours in the file, half a head apart in the original
            state[f'layers.{b}.{block[part]}.{last}'] = x
        def tensors(d): return {k: torch.tensor(np.array(v, dtype=np.float64)) for k, v in d.items()}
        self.net.load_state_dict(tensors(state)); self.adapter.load_state_dict(tensors({'fc1.weight': projection[0], 'fc2.weight': projection[1]})); self.projection.load_state_dict(tensors({'weight': projection[2]}))
        self.processor = p.MuseGlimmerImageProcessor(patch_size=t.patch)

    def rows(self, pixels, most=4096):
        from PIL import Image; m = self.module; real = m.get_vision_interpolation_indices_and_weights; seen = self.processor(images=[Image.fromarray(pixels)], return_tensors='pt', max_image_tokens=most)
        # transformers up to 5.27 gives every version the places of 1.0, columns before rows; 1.5 has them in the usual order (transformers pull request 52262, llama.cpp muse-glimmer.cpp)
        if self.tower.projector != 'muse-glimmer': m.get_vision_interpolation_indices_and_weights = lambda grid, **k: real(grid[:, [0, 2, 1]], **k)
        try: out = self.projection(self.adapter(self.net(seen['pixel_values'].double(), seen['image_grid_thw']).last_hidden_state)).detach().numpy()
        finally: m.get_vision_interpolation_indices_and_weights = real
        return out, seen['image_grid_thw'][0].tolist()


def neighbours(x, heads):
    """A query or key matrix of the file, where the values that turn together are neighbours, as the original has it: half a head apart."""
    return x.reshape(heads, x.shape[0] // heads // 2, 2, *x.shape[1:]).swapaxes(1, 2).reshape(x.shape)


class Pixtral:
    """The tower of Mistral's models, its projection and its image processor in transformers; with a small language model the whole of it."""
    def __init__(self, t, case, model=None, model_case=0):
        import torch; from transformers import AutoModelForImageTextToText, Mistral3Config, MistralConfig, PixtralVisionConfig, PixtralImageProcessor; self.tower = t; w = weights(case, t.tensors); m = model or Model('x', 'llama').blocks()
        sight = PixtralVisionConfig(hidden_size=t.width, intermediate_size=t.inner, num_hidden_layers=t.blocks, num_attention_heads=t.heads, patch_size=t.patch, image_size=224, hidden_act='silu', rope_parameters={'rope_type': 'axial', 'rope_theta': 10000.0})
        words = MistralConfig(vocab_size=VOCAB, hidden_size=m.embd, intermediate_size=m.ff, num_hidden_layers=m.layers, num_attention_heads=m.heads, num_key_value_heads=m.kv, head_dim=m.head, hidden_act='silu', rms_norm_eps=1e-5, sliding_window=None,
                              rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0}, tie_word_embeddings=True, pad_token_id=0, bos_token_id=1, eos_token_id=2)
        config = Mistral3Config(vision_config=sight, text_config=words, image_token_index=PICTURE_TOKEN, projector_hidden_act='gelu', multimodal_projector_bias=t.offsets, spatial_merge_size=t.merge, tie_word_embeddings=True); config._attn_implementation = 'eager'
        self.net = AutoModelForImageTextToText.from_config(config, attn_implementation='eager').double().eval(); state = {}; see, put = 'model.vision_tower.', 'model.multi_modal_projector.'
        names = {'v.patch_embd': see + 'patch_conv', 'v.pre_ln': see + 'ln_pre', 'mm.input_norm': put + 'norm', 'mm.patch_merger': put + 'patch_merger.merging_layer', 'mm.1': put + 'linear_1', 'mm.2': put + 'linear_2'}
        block = {'ln1': 'attention_norm', 'ln2': 'ffn_norm', 'attn_q': 'attention.q_proj', 'attn_k': 'attention.k_proj', 'attn_v': 'attention.v_proj', 'attn_out': 'attention.o_proj', 'ffn_gate': 'feed_forward.gate_proj', 'ffn_up': 'feed_forward.up_proj', 'ffn_down': 'feed_forward.down_proj'}
        for name, x in w.items():
            if name == 'v.token_embd.img_break': continue           # the original takes the language model's own
            base, last = name.rsplit('.', 1)
            if base in names: state[f'{names[base]}.{last}'] = x; continue
            _, _, b, part = base.split('.'); state[f'{see}transformer.layers.{b}.{block[part]}.{last}'] = neighbours(x, t.heads) if part in ('attn_q', 'attn_k') else x
        block = {'attn_norm': 'input_layernorm', 'ffn_norm': 'post_attention_layernorm', 'attn_q': 'self_attn.q_proj', 'attn_k': 'self_attn.k_proj', 'attn_v': 'self_attn.v_proj', 'attn_output': 'self_attn.o_proj', 'ffn_gate': 'mlp.gate_proj', 'ffn_up': 'mlp.up_proj', 'ffn_down': 'mlp.down_proj'}
        for name, x in weights(model_case, m.tensors).items():
            base = name.removesuffix('.weight'); say = 'model.language_model.'
            if not base.startswith('blk.'): state[say + {'token_embd': 'embed_tokens', 'output_norm': 'norm'}[base] + '.weight'] = x; continue
            _, l, part = base.split('.'); state[f'{say}layers.{l}.{block[part]}.weight'] = neighbours(x, m.heads if part == 'attn_q' else m.kv) if part in ('attn_q', 'attn_k') else x
        missing, unexpected = self.net.load_state_dict({k: torch.tensor(np.array(v, dtype=np.float64)) for k, v in state.items()}, strict=False)
        missing = [x for x in missing if 'lm_head' not in x and (t.merge > 1 or 'projector.norm' not in x and 'patch_merger' not in x)]          # Pixtral 12B has neither
        if missing or unexpected: raise SystemExit(f'{t.name}: missing {missing[:9]}, unexpected {unexpected[:9]}')
        self.net.tie_weights(); self.processor = PixtralImageProcessor(size={'longest_edge': 224}, patch_size={'height': t.patch * t.merge, 'width': t.patch * t.merge}, image_mean=t.keys['clip.vision.image_mean'], image_std=t.keys['clip.vision.image_std'])

    def rows(self, pixels):
        import torch; from PIL import Image; seen = self.processor(images=[Image.fromarray(pixels)], return_tensors='pt'); values = seen['pixel_values'].double(); sizes = [tuple(int(v) for v in seen['image_sizes'][0])]; net = self.net.model
        x = net.vision_tower(values, image_sizes=torch.tensor(sizes)).last_hidden_state.squeeze(0); p = net.multi_modal_projector
        out = p(x, torch.tensor(sizes)) if self.tower.merge > 1 else p.linear_2(p.act(p.linear_1(x))); return out.detach().numpy(), sizes[0]

    def logprobs(self, ids, pixels=None):
        import torch; from PIL import Image; more = {}
        if pixels is not None: seen = self.processor(images=[Image.fromarray(pixels)], return_tensors='pt'); more = {'pixel_values': seen['pixel_values'].double(), 'image_sizes': torch.as_tensor(np.array(seen['image_sizes']))}
        return torch.log_softmax(self.net(input_ids=torch.tensor([ids]), **more).logits[0].double(), -1).detach().numpy()


class Whole:
    """Qwen3-VL, Qwen2.5-VL and Gemma 3 with their towers in transformers."""
    WORDS = {'attn_norm': 'input_layernorm', 'attn_q': 'self_attn.q_proj', 'attn_k': 'self_attn.k_proj', 'attn_v': 'self_attn.v_proj', 'attn_output': 'self_attn.o_proj', 'attn_q_norm': 'self_attn.q_norm', 'attn_k_norm': 'self_attn.k_norm', 'ffn_gate': 'mlp.gate_proj',
             'ffn_up': 'mlp.up_proj', 'ffn_down': 'mlp.down_proj', 'ffn_norm': 'post_attention_layernorm'}

    def __init__(self, t, case, m, model_case):
        import torch, transformers as f; self.tower, self.kind = t, t.projector; w = weights(case, t.tensors); gemma = self.kind == 'gemma3'; old = self.kind == 'qwen2.5vl_merger'
        words = dict(vocab_size=VOCAB, hidden_size=m.embd, intermediate_size=m.ff, num_hidden_layers=m.layers, num_attention_heads=m.heads, num_key_value_heads=m.kv, head_dim=m.head, rms_norm_eps=1e-5, pad_token_id=0, bos_token_id=1, eos_token_id=2, max_position_embeddings=4096)
        sight = dict(hidden_size=t.width, intermediate_size=t.inner, patch_size=t.patch); block = dict(self.WORDS)
        if gemma:
            words |= dict(query_pre_attn_scalar=m.head, sliding_window=kinds.WINDOW, layer_types=['full_attention' if l % 6 == 5 else 'sliding_attention' for l in range(m.layers)], hidden_activation='gelu_pytorch_tanh',
                          rope_parameters={'full_attention': {'rope_type': 'default', 'rope_theta': 1000000.0}, 'sliding_attention': {'rope_type': 'default', 'rope_theta': 10000.0}})
            sight |= dict(num_hidden_layers=t.blocks, num_attention_heads=t.heads, image_size=t.side * t.patch, layer_norm_eps=1e-6, hidden_act='gelu_pytorch_tanh', vision_use_head=False)
            config = f.Gemma3Config(text_config=f.Gemma3TextConfig(**words), vision_config=f.SiglipVisionConfig(**sight), mm_tokens_per_image=(t.side // t.merge) ** 2, image_token_index=PICTURE_TOKEN, boi_token_index=91, eoi_token_index=92, tie_word_embeddings=True)
            block |= {'post_attention_norm': 'post_attention_layernorm', 'ffn_norm': 'pre_feedforward_layernorm', 'post_ffw_norm': 'post_feedforward_layernorm'}
            see = {'v.patch_embd': 'embeddings.patch_embedding', 'v.position_embd': 'embeddings.position_embedding', 'v.post_ln': 'post_layernorm', 'mm.soft_emb_norm': 'mm_soft_emb_norm'}
            part_of = {'ln1': 'layer_norm1', 'ln2': 'layer_norm2', 'attn_q': 'self_attn.q_proj', 'attn_k': 'self_attn.k_proj', 'attn_v': 'self_attn.v_proj', 'attn_out': 'self_attn.out_proj', 'ffn_down': 'mlp.fc1', 'ffn_up': 'mlp.fc2'}; layers = 'encoder.layers'
        else:
            turn = {'rope_type': 'default', 'rope_theta': 10000.0, 'mrope_section': m.meta[f'{m.kind}.rope.dimension_sections'][:3]}; sight |= dict(depth=t.blocks, num_heads=t.heads, spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=t.out)
            ids = dict(image_token_id=PICTURE_TOKEN, video_token_id=95, vision_start_token_id=91, vision_end_token_id=92, tie_word_embeddings=not old)
            if old:
                del words['head_dim']; sight |= dict(window_size=8 * t.patch, fullatt_block_indexes=[b for b in range(t.blocks) if (b + 1) % t.every == 0], hidden_act='silu'); config = f.Qwen2_5_VLConfig(text_config=words | {'rope_parameters': turn}, vision_config=sight, **ids)
            else: sight |= dict(num_position_embeddings=t.side ** 2, deepstack_visual_indexes=list(t.inside), hidden_act='gelu_pytorch_tanh'); config = f.Qwen3VLConfig(text_config=words | {'rope_parameters': turn | {'mrope_interleaved': True}, 'attention_bias': False}, vision_config=sight, **ids)
            merger = ('merger.ln_q', 'merger.mlp.0', 'merger.mlp.2') if old else ('merger.norm', 'merger.linear_fc1', 'merger.linear_fc2'); see = {'v.patch_embd': 'patch_embed.proj', 'v.position_embd': 'pos_embed', 'v.post_ln': merger[0], 'mm.0': merger[1], 'mm.2': merger[2]}
            part_of = {'ln1': 'norm1', 'ln2': 'norm2', 'attn_qkv': 'attn.qkv', 'attn_out': 'attn.proj'} | ({'ffn_gate': 'mlp.gate_proj', 'ffn_up': 'mlp.up_proj', 'ffn_down': 'mlp.down_proj'} if old else {'ffn_up': 'mlp.linear_fc1', 'ffn_down': 'mlp.linear_fc2'}); layers = 'blocks'
        self.net = f.AutoModelForImageTextToText.from_config(config, attn_implementation='eager').double().eval(); own = self.net.state_dict(); state = {}
        def put(where, name, x):
            found = [k for k in own if (k.endswith('.' + name)) and where in k]
            if len(found) != 1: raise SystemExit(f'{t.name}: {name} is {found} in transformers')
            state[found[0]] = x
        if not gemma:
            halves = [w.pop('v.patch_embd.weight'), w.pop('v.patch_embd.weight.1')]; put('visual', 'patch_embed.proj.weight', np.stack(halves, axis=2))
            if old:
                for b in range(t.blocks):
                    for last in ('weight', 'bias'): put('visual', f'blocks.{b}.attn.qkv.{last}', np.concatenate([w.pop(f'v.blk.{b}.attn_{c}.{last}') for c in 'qkv']))
        else: put('projector', 'mm_input_projection_weight', w.pop('mm.input_projection.weight')); w['mm.soft_emb_norm.weight'] = w['mm.soft_emb_norm.weight'] - 1       # Gemma3RMSNorm multiplies by 1 + weight, a GGUF file has the sum
        for name, x in w.items():
            base, last = name.rsplit('.', 1); where = 'visual' if not gemma else 'projector' if name.startswith('mm.') else 'vision_tower'
            if base in see: put(where, f'{see[base]}.{last}', x); continue
            if name.startswith('v.deepstack.'): _, _, b, part = base.split('.'); put(where, f'deepstack_merger_list.{t.inside.index(int(b))}.{ {"norm": "norm", "fc1": "linear_fc1", "fc2": "linear_fc2"}[part]}.{last}', x); continue
            _, _, b, part = base.split('.'); put(where, f'{layers}.{b}.{part_of[part]}.{last}', x)
        for name, x in weights(model_case, m.tensors).items():
            base, last = name.rsplit('.', 1)
            if gemma and base.endswith('norm'): x = x - 1
            if base == 'output': state['lm_head.weight'] = x; continue
            if not base.startswith('blk.'): put('language_model', {'token_embd': 'embed_tokens', 'output_norm': 'norm'}[base] + '.weight', x) if base == 'token_embd' else state.update({next(k for k in own if k.endswith('language_model.norm.weight')): x}); continue
            _, l, part = base.split('.'); put('language_model', f'layers.{l}.{block[part]}.{last}', x)
        missing, unexpected = self.net.load_state_dict({k: torch.tensor(np.array(v, dtype=np.float64)) for k, v in state.items()}, strict=False); missing = [x for x in missing if old or 'lm_head' not in x]
        if missing or unexpected: raise SystemExit(f'{t.name}: missing {missing[:9]}, unexpected {unexpected[:9]}')
        if not old: self.net.tie_weights()

    def given(self, pixels):
        """What the model takes of a picture."""
        import torch; from PIL import Image; t = self.tower
        if self.kind == 'gemma3':
            from transformers import Gemma3ImageProcessor; side = t.side * t.patch
            return {'pixel_values': Gemma3ImageProcessor(size={'height': side, 'width': side}, image_mean=[.5] * 3, image_std=[.5] * 3, do_pan_and_scan=False)(images=[Image.fromarray(pixels)], return_tensors='pt')['pixel_values'].double()}
        P = t.patch; x = torch.tensor(pixels).permute(2, 0, 1).double() / 255; x = (x - .5) / .5; rows, columns = x.shape[1] // P, x.shape[2] // P
        x = x.reshape(3, rows // 2, 2, P, columns // 2, 2, P).permute(1, 4, 2, 5, 0, 3, 6).reshape(rows * columns, 3, 1, P, P).expand(-1, -1, 2, -1, -1).reshape(rows * columns, -1)
        return {'pixel_values': x, 'image_grid_thw': torch.tensor([[1, rows, columns]])}

    def rows(self, pixels):
        import torch; g = self.given(pixels); net = self.net.model
        if self.kind == 'gemma3': return net.multi_modal_projector(net.vision_tower(g['pixel_values']).last_hidden_state)[0].detach().numpy()
        o = net.visual(g['pixel_values'], grid_thw=g['image_grid_thw']); return torch.cat([o.pooler_output, *(getattr(o, 'deepstack_features', None) or [])]).detach().numpy()

    def logprobs(self, ids, pixels=None):
        import torch; more = {}
        if pixels is not None: more = self.given(pixels); more['token_type_ids' if self.kind == 'gemma3' else 'mm_token_type_ids'] = torch.tensor([[1 if x == PICTURE_TOKEN else 0 for x in ids]])
        return torch.log_softmax(self.net(input_ids=torch.tensor([ids]), **more).logits[0].double(), -1).detach().numpy()


def whole(out, towers, kinds_file):
    """The towers with their language models; returns the entries of the towers in their order."""
    for i, (make, plain, tower, both, (columns, rows)) in enumerate(WHOLE, len(TALKS) + len(LINES)):
        t = towers[tower]; block = t.patch * t.merge
        if kinds_file:
            case = next(c for c in json.load(open(kinds_file))['cases'] if c['name'] == plain); net = Whole(t, FIRST + tower, kinds.CASES[case['case'] - 1](), case['case']) ; worst = 0
            for part in (net.net.config, net.net.model.config): part.image_token_id = 9999       # these prompts use every token as text
            for run in case['runs']:
                lp = net.logprobs(run['prompt'] + [s['token'] for s in run['steps']][:-1]); worst = max(worst, *(np.abs(lp[len(run['prompt']) - 1 + k] - np.array(s['logprobs'])).max() for k, s in enumerate(run['steps'])))
            print(f'{plain} without pictures, the largest difference between transformers and llama.cpp: {worst:.2e}'); assert worst < 1e-3
        m, case = make(), 200 + i; net = Whole(t, FIRST + tower, m, case); shots = []; at = 10 * tower
        for number, (c, r) in enumerate([(5, 5)] if t.projector == 'gemma3' else [(9, 5), (1, 5), (7, 1)]):
            rows_out = net.rows(picture(at + number, c * block, r * block)); assert rows_out.shape == (c * r * (1 + len(getattr(t, 'inside', ()))), t.out), rows_out.shape; shots.append({'picture': at + number, 'width': c * block, 'height': r * block, 'rows': rounded(rows_out)})
        if t.projector == 'gemma3':         # every picture becomes a square
            for number, (width, height) in enumerate(((37, 50), (400, 210)), 5):
                rows_out = net.rows(picture(at + number, width, height)); some = [0, len(rows_out) // 3, len(rows_out) - 1]; shots.append({'picture': at + number, 'width': width, 'height': height, 'fit': [5 * block, 5 * block], 'some': some, 'rows': rounded(rows_out[some])})
        out['towers'].append({'case': FIRST + tower, 'name': t.name, 'kind': 'clip', 'meta': t.keys, 'tensors': t.tensors, 'pictures': shots}); print(t.name, 'largest value', max(abs(v) for s in shots for v in s['rows']))
        number = 90 + i; pixels = picture(number, columns * block, rows * block); n = columns * rows; ids = HEAD + [PICTURE_TOKEN] * n + TAIL + STEPS; first = len(HEAD) + n + len(TAIL) - 1; lp = net.logprobs(ids, pixels)
        print(f'{m.name}: a black picture moves the log-probabilities by up to {np.abs(lp[first:] - net.logprobs(ids, pixels * 0)[first:]).max():.3f}')
        out['talks'].append({'case': case, 'name': m.name, 'kind': m.kind, 'meta': m.meta, 'tensors': m.tensors, 'tower': tower, 'both': both, 'picture': number, 'width': columns * block, 'height': rows * block, 'head': HEAD, 'tail': TAIL, 'steps': STEPS,
                             'logprobs': [[round(float(v), 6) for v in lp[first + s]] for s in range(len(STEPS) + 1)]})


def pixtral_shots(t, i):
    net = Pixtral(t, FIRST + i); block = t.patch * t.merge; shots = []
    for number, (columns, rows) in enumerate(((5, 3), (1, 5), (7, 1))):
        rows_out, size = net.rows(picture(10 * i + number, columns * block, rows * block)); assert size == (rows * block, columns * block) and rows_out.shape == (columns * rows, t.out)
        shots.append({'picture': 10 * i + number, 'width': columns * block, 'height': rows * block, 'rows': rounded(rows_out)})
    for number, (width, height) in enumerate(((37, 50), (400, 210)), 5):         # brought up to whole blocks; made smaller first
        rows_out, (h, w) = net.rows(picture(10 * i + number, width, height)); some = [0, len(rows_out) // 3, len(rows_out) - 1]
        shots.append({'picture': 10 * i + number, 'width': width, 'height': height, 'fit': [w, h], 'some': some, 'rows': rounded(rows_out[some])})
    return shots


def pixtral_sizes(out):
    from transformers.models.pixtral.image_processing_pixtral import get_resize_output_image_size as size
    for width, height, edge, block in ((640, 480, 1540, 28), (1920, 1080, 1540, 28), (4032, 3024, 1540, 28), (1540, 1540, 1540, 28), (1541, 1540, 1540, 28), (3000, 40, 1540, 28), (20, 4000, 1540, 28), (767, 1023, 1540, 28), (29, 28, 1540, 28), (1, 1, 1540, 28), (4032, 3024, 1024, 16)):
        h, w = size(np.zeros((height, width, 3), dtype=np.uint8), (edge, edge), (block, block), 'channels_last'); out['pixtral_sizes'].append([width, height, edge, block, w, h])


def muse_shots(t, i):
    net = Muse(t, FIRST + i); block = t.patch * t.merge; shots = []
    # with windows of 2 x 2 rows the first picture has windows of four sizes, the second one window, the third two sizes
    for number, (columns, rows) in enumerate(((5, 3), (2, 2), (1, 5))):
        rows_out, grid = net.rows(picture(10 * i + number, columns * block, rows * block)); assert grid == [1, 2 * rows, 2 * columns] and rows_out.shape == (columns * rows, t.out)
        shots.append({'picture': 10 * i + number, 'width': columns * block, 'height': rows * block, 'rows': rounded(rows_out)})
    for number, (width, height) in enumerate(((37, 50), (400, 210)), 5):
        most = 40; rows_out, (_, rows, columns) = net.rows(picture(10 * i + number, width, height), most); some = [0, len(rows_out) // 3, len(rows_out) - 1]
        shots.append({'picture': 10 * i + number, 'width': width, 'height': height, 'most': most, 'fit': [columns * t.patch, rows * t.patch], 'some': some, 'rows': rounded(rows_out[some])})
    return shots


def lanczos(out):
    """The levels of two pictures after the original's resize."""
    import base64, torch, torchvision.transforms.v2.functional as tvf; from PIL import Image
    for number, width, height, to_width, to_height in ((80, 37, 50, 40, 48), (81, 200, 105, 72, 40)):
        pixels = picture(number, width, height); sized = tvf.resize(torch.tensor(pixels).permute(2, 0, 1), [to_height, to_width], tvf.InterpolationMode.LANCZOS, antialias=True).permute(1, 2, 0).numpy()
        pillow = np.asarray(Image.fromarray(pixels).resize((to_width, to_height), Image.Resampling.LANCZOS)).astype(int); far = np.abs(pillow - sized)
        print(f'lanczos {width} x {height} to {to_width} x {to_height}: torchvision and Pillow at most {far.max()} levels apart, {(far > 0).sum()} of {far.size} differ')
        out['lanczos'].append([number, width, height, to_width, to_height, base64.b64encode(sized.astype(np.uint8).tobytes()).decode()])


def muse_sizes(out):
    import itertools; from transformers.models.muse_glimmer.image_processing_muse_glimmer import smart_resize
    for width, height, most in ((640, 480, 4096), (1920, 1080, 4096), (4032, 3024, 4096), (4032, 3024, 1024), (280, 280, 4096), (3000, 20, 1024), (10, 4000, 1024), (767, 1023, 100), (49, 31, 4096), (29, 30, 1)):
        h, w = smart_resize(height, width, 28, most); out['muse_sizes'].append([width, height, most, w, h])


def rounded(x, digits=6): return [float(f'{v:.{digits}g}') for v in np.asarray(x, dtype=np.float64).reshape(-1)]


def main():
    a = argparse.ArgumentParser(); a.add_argument('--out', required=True); a.add_argument('--kinds'); a.add_argument('--only'); o = a.parse_args(); import torch, transformers
    from transformers.models.gemma4.image_processing_gemma4 import get_aspect_ratio_preserving_size as gemma4_size; import torchvision.transforms.v2.functional as tvf
    torch.set_num_threads(1); towers = [c() for c in CASES]; plain = Model('x', 'gemma4', layers=3, rope__freq_base=1000000.0, attention__sliding_window=16).gemma4(); out = {'transformers': transformers.__version__, 'torch': torch.__version__, 'towers': [], 'talks': [], 'sizes': []}

    if o.kinds:         # is the language model in transformers the one of the GGUF? llama.cpp's numbers for the kind say so
        for case in json.load(open(o.kinds))['cases']:
            if case['name'] != 'gemma4': continue
            m = kinds.CASES[case['case'] - 1](); net = gemma4(towers[0], m, FIRST, case['case'], False); worst = 0; net.config.image_token_id = 9999      # these prompts use every token as text
            for run in case['runs']:
                ids = run['prompt'] + [s['token'] for s in run['steps']][:-1]; lp = torch.log_softmax(net(input_ids=torch.tensor([ids])).logits[0].double(), -1).detach().numpy()
                far = [np.abs(lp[len(run['prompt']) - 1 + i] - np.array(s['logprobs'])).max() for i, s in enumerate(run['steps'])]; worst = max(worst, *far); print(f'gemma4, {len(run["prompt"])} tokens:', ' '.join(f'{d:.2e}' for d in far))
            print(f'gemma4 without pictures: transformers and llama.cpp at most {worst:.2e} apart'); assert worst < 1e-3
        case = next(c for c in json.load(open(o.kinds))['cases'] if c['name'] == 'llama'); net = Pixtral(towers[7], FIRST + 7, kinds.CASES[case['case'] - 1](), case['case']); net.net.config.image_token_id = 9999; worst = 0
        for run in case['runs']:
            lp = net.logprobs(run['prompt'] + [s['token'] for s in run['steps']][:-1]); worst = max(worst, *(np.abs(lp[len(run['prompt']) - 1 + i] - np.array(s['logprobs'])).max() for i, s in enumerate(run['steps'])))
        print(f'llama without pictures, the largest difference between transformers and llama.cpp: {worst:.2e}'); assert worst < 1e-3

    for i, t in enumerate(towers):
        if any(i == w[2] for w in WHOLE): continue       # below
        if t.projector == 'inkling2v':
            # whole blocks; pictures that leave a part of their last blocks empty, one smaller than a block; a transparent one, which the original lays over a checkerboard
            net = Inkling2(t, FIRST + i, plain); block = t.patch * t.merge; shots = []
            for number, (width, height, clear) in enumerate(((3 * block, 2 * block, False), (block, 5 * block, False), (4 * block - 3, 2 * block + 1, False), (3, 5, False), (3 * block + 2, 3 * block - 1, True))):
                pixels = picture(10 * i + number, width, height)
                if clear: pixels = np.concatenate([pixels, picture(10 * i + 9, width, height)[..., :1]], axis=2)
                rows_out, (_, rows, columns) = net.rows(pixels); assert rows_out.shape == (columns * rows, t.out)
                shots.append({'picture': 10 * i + number, 'width': width, 'height': height, 'whole': True, 'fit': [columns * block, rows * block], 'rows': rounded(rows_out)} | ({'alpha': 10 * i + 9} if clear else {}))
            out['towers'].append({'case': FIRST + i, 'name': t.name, 'kind': 'clip', 'meta': t.keys, 'tensors': t.tensors, 'pictures': shots}); print(t.name, 'largest value', max(abs(v) for s in shots for v in s['rows'])); continue
        if t.projector.startswith('muse'):
            shots = muse_shots(t, i); out['towers'].append({'case': FIRST + i, 'name': t.name, 'kind': 'clip', 'meta': t.keys, 'tensors': t.tensors, 'pictures': shots}); print(t.name, 'largest value', max(abs(v) for s in shots for v in s['rows'])); continue
        if t.projector == 'pixtral':
            shots = pixtral_shots(t, i); out['towers'].append({'case': FIRST + i, 'name': t.name, 'kind': 'clip', 'meta': t.keys, 'tensors': t.tensors, 'pictures': shots}); print(t.name, 'largest value', max(abs(v) for s in shots for v in s['rows'])); continue
        net = Gemma4(t, FIRST + i, plain); block = t.patch * t.merge; shots = []
        for number, (columns, rows) in enumerate(((3, 2), (1, 5), (7, 1))):
            pixels = picture(10 * i + number, columns * block, rows * block); rows_out = net.rows(pixels)
            assert rows_out.shape == (columns * rows, t.out); shots.append({'picture': 10 * i + number, 'width': columns * block, 'height': rows * block, 'rows': rounded(rows_out)})
        # a picture that has to be made larger first, and one that has to be made smaller: what the original's image processor does
        for number, (width, height) in enumerate(((37, 50), (400, 210)), 5):
            most = 40; h, w = gemma4_size(height, width, t.patch, most * t.merge ** 2, t.merge); pixels = picture(10 * i + number, width, height)
            sized = tvf.resize(torch.tensor(pixels).permute(2, 0, 1), [h, w], tvf.InterpolationMode.BICUBIC, antialias=True).permute(1, 2, 0).numpy(); rows_out = net.rows(sized)
            some = [0, len(rows_out) // 3, len(rows_out) - 1]
            shots.append({'picture': 10 * i + number, 'width': width, 'height': height, 'most': most, 'fit': [w, h], 'some': some, 'rows': rounded(rows_out[some])})
        out['towers'].append({'case': FIRST + i, 'name': t.name, 'kind': 'clip', 'meta': t.keys, 'tensors': t.tensors, 'pictures': shots})
        print(t.name, 'largest value', max(abs(v) for s in shots for v in s['rows']))

    for i, (make, tower, both, (columns, rows)) in enumerate(TALKS):
        m, t, case = make(), towers[tower], 200 + i; net = gemma4(t, m, FIRST + tower, case, both); block = t.patch * t.merge; number = 90 + i; pixels = picture(number, columns * block, rows * block); patches, places = gemma4_patches(t, pixels)
        n = columns * rows; ids = HEAD + [PICTURE_TOKEN] * n + TAIL + STEPS; kind = torch.tensor([[1 if x == PICTURE_TOKEN else 0 for x in ids]])
        lp = torch.log_softmax(net(input_ids=torch.tensor([ids]), pixel_values=patches, image_position_ids=places, mm_token_type_ids=kind).logits[0].double(), -1).detach().numpy(); first = len(HEAD) + n + len(TAIL) - 1
        blind = torch.log_softmax(net(input_ids=torch.tensor([ids]), pixel_values=patches * 0 + .5, image_position_ids=places, mm_token_type_ids=kind).logits[0].double(), -1).detach().numpy()
        print(f'{m.name}: a grey picture moves the log-probabilities by up to {np.abs(lp[first:] - blind[first:]).max():.3f}')
        if both:        # can the case tell the rule from a picture that is read like words?
            words = torch.log_softmax(net(input_ids=torch.tensor([ids]), pixel_values=patches, image_position_ids=places, mm_token_type_ids=kind * 0).logits[0].double(), -1).detach().numpy(); far = np.abs(lp[first:] - words[first:]).max()
            print(f'{m.name}: read like words {far:.3f} apart'); assert far > .02
        out['talks'].append({'case': case, 'name': m.name, 'kind': m.kind, 'meta': m.meta, 'tensors': m.tensors, 'tower': tower, 'both': both, 'picture': number, 'width': columns * block, 'height': rows * block, 'head': HEAD, 'tail': TAIL, 'steps': STEPS,
                             'logprobs': [[round(float(v), 6) for v in lp[first + s]] for s in range(len(STEPS) + 1)]})

    for i, (make, tower, (columns, rows)) in enumerate(LINES, len(TALKS)):
        m, t, case = make(), towers[tower], 200 + i; net = Pixtral(t, FIRST + tower, m, case); block = t.patch * t.merge; number = 90 + i; pixels = picture(number, columns * block, rows * block)
        lines = sum(([PICTURE_TOKEN] * columns + [BETWEEN] for _ in range(rows)), [])[:-1]; tail = [BEHIND] + TAIL; ids = HEAD + lines + tail + STEPS; first = len(HEAD) + len(lines) + len(tail) - 1; lp = net.logprobs(ids, pixels)
        print(f'{m.name}: a black picture moves the log-probabilities by up to {np.abs(lp[first:] - net.logprobs(ids, pixels * 0)[first:]).max():.3f}')
        out['talks'].append({'case': case, 'name': m.name, 'kind': m.kind, 'meta': m.meta, 'tensors': m.tensors, 'tower': tower, 'both': False, 'between': BETWEEN, 'picture': number, 'width': columns * block, 'height': rows * block, 'head': HEAD, 'tail': tail, 'steps': STEPS,
                             'logprobs': [[round(float(v), 6) for v in lp[first + s]] for s in range(len(STEPS) + 1)]})

    whole(out, towers, o.kinds)
    for width, height, most in ((640, 480, 280), (1920, 1080, 280), (48, 48, 70), (3000, 20, 280), (10, 4000, 70), (4032, 3024, 1120), (5000, 1, 70), (767, 1023, 560), (49, 31, 140)):
        h, w = gemma4_size(height, width, 16, most * 9, 3); out['sizes'].append([width, height, most, w, h])
    out['muse_sizes'], out['lanczos'], out['pixtral_sizes'] = [], [], []; muse_sizes(out); lanczos(out); pixtral_sizes(out)
    json.dump(out, open(o.out, 'w'), separators=(',', ':')); print(len(out['towers']), 'towers,', len(out['talks']), 'talks,', os.path.getsize(o.out), 'bytes; transformers', transformers.__version__)


if __name__ == '__main__': main()
