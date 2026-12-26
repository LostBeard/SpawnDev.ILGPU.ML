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
        self.name, self.projector, self.width, self.heads, self.head, self.inner, self.blocks, self.patch, self.out = name, projector, width, heads, width // heads, inner, blocks, patch, out; self.keys, self.tensors = {}, []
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


def gemma4e():
    """Gemma 4 with embeddings of its own for every block (E2B, E4B): windows in every block but each third one."""
    m = Model('gemma4 with pictures, embeddings for each block', 'gemma4', layers=6, embedding=.4, attention__sliding_window=kinds.WINDOW, rope__freq_base=1000000.0, final_logit_softcapping=3.0).gemma4(); n = 8
    m.key('embedding_length_per_layer_input', n); m.add('per_layer_token_embd.weight', [n * m.layers, VOCAB], 0, 1); m.linear('per_layer_model_proj', m.embd, n * m.layers); m.norm('per_layer_proj_norm', n)
    for l in range(m.layers): b = f'blk.{l}.'; m.linear(b + 'inp_gate', m.embd, n); m.linear(b + 'proj', n, m.embd); m.norm(b + 'post_norm')
    return m


CASES = [
    lambda: Tower('gemma4v, matrices with limits', 'gemma4v').gemma4v(),
    lambda: Tower('gemma4v, its rows moved and scaled, blocks of 2 x 2', 'gemma4v', width=48, heads=4, blocks=3).gemma4v(merge=2, limits=False, standard=True),
]
# language models with a picture in the prompt: the model, its tower, whether a picture's tokens see each other, columns and rows of the picture's tokens
TALKS = [
    (gemma4e, 0, False, (5, 4)),
    (lambda: Model('gemma4 with pictures that see all of themselves', 'gemma4', layers=6, heads=3, kv=1, head=8, embedding=.4, attention__sliding_window=kinds.WINDOW, rope__freq_base=1000000.0).gemma4(), 0, True, (5, 4)),        # 20 tokens, more than the window of 16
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
                            global_head_dim=m['attention.key_length'], rms_norm_eps=m['attention.layer_norm_rms_epsilon'], sliding_window=m['attention.sliding_window'], layer_types=kinds_of, final_logit_softcapping=m.get('final_logit_softcapping'),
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

    for i, t in enumerate(towers):
        net = gemma4(t, plain, FIRST + i, 1, False) if t.out == plain.embd else None; block = t.patch * t.merge; shots = []
        for number, (columns, rows) in enumerate(((3, 2), (1, 5), (7, 1))):
            pixels = picture(10 * i + number, columns * block, rows * block); patches, places = gemma4_patches(t, pixels); rows_out = net.model.get_image_features(patches, places, return_dict=True).pooler_output[0].detach().numpy()
            assert rows_out.shape == (columns * rows, t.out); shots.append({'picture': 10 * i + number, 'width': columns * block, 'height': rows * block, 'rows': rounded(rows_out)})
        # a picture that has to be made larger first, and one that has to be made smaller: what the original's image processor does
        for number, (width, height) in enumerate(((37, 50), (400, 210)), 5):
            most = 40; h, w = gemma4_size(height, width, t.patch, most * t.merge ** 2, t.merge); pixels = picture(10 * i + number, width, height)
            sized = tvf.resize(torch.tensor(pixels).permute(2, 0, 1), [h, w], tvf.InterpolationMode.BICUBIC, antialias=True).permute(1, 2, 0).numpy(); patches, places = gemma4_patches(t, sized)
            rows_out = net.model.get_image_features(patches, places, return_dict=True).pooler_output[0].detach().numpy(); some = [0, len(rows_out) // 3, len(rows_out) - 1]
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

    for width, height, most in ((640, 480, 280), (1920, 1080, 280), (48, 48, 70), (3000, 20, 280), (10, 4000, 70), (4032, 3024, 1120), (5000, 1, 70), (767, 1023, 560), (49, 31, 140)):
        h, w = gemma4_size(height, width, 16, most * 9, 3); out['sizes'].append([width, height, most, w, h])
    json.dump(out, open(o.out, 'w'), separators=(',', ':')); print(len(out['towers']), 'towers,', len(out['talks']), 'talks,', os.path.getsize(o.out), 'bytes; transformers', transformers.__version__)


if __name__ == '__main__': main()
