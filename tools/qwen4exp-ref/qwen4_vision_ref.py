"""Numpy reference of Qwen4's vision tower (mmproj GGUF, clip.projector_type = qwen3vl_merger), one still picture.

Written from llama.cpp's tools/mtmd/models/qwen3vl.cpp and mtmd-subcontext.cpp (MIT) and the GGUF metadata. The oracle for the SpawnDev.ILGPU.ML port (Plans/qwen4-vision-2026-12-22.md).

Usage: python qwen4_vision_ref.py --mmproj <mmproj-F16.gguf> [--size W H] [--dump out.npz] [--tanh-merger]
The picture is drawn here (test_picture), sides must be multiples of 32: no resizing is involved. fp32, weights dequantized.

The merger has the exact GELU, as the original does (transformers, modeling_qwen4_moe.py, nn.GELU); the blocks have the tanh form (hidden_act gelu_pytorch_tanh). llama.cpp takes the tanh form in both: --tanh-merger
compares with it (vision_llama.py). What is left then, 0.0011 rms of 0.065 on the test picture, is its rounding to 16 bits: with the patch input and the GELU rounded alike it falls to 0.00003.
"""
import argparse, sys, time
import numpy as np

def test_picture(w, h):
    """uint8 [h, w, 3]: white, a red disc on the left, a blue square on the right, a green bar below, and a faint gradient so that no two patches are equal."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    p = np.stack([250 - 12 * x / w, 250 - 12 * y / h, 245 - 6 * (x + y) / (w + h)], -1)
    p[(x - w * .28) ** 2 + (y - h * .4) ** 2 < (min(w, h) * .2) ** 2] = (215, 30, 35)
    p[(abs(x - w * .72) < min(w, h) * .17) & (abs(y - h * .4) < min(w, h) * .17)] = (30, 60, 205)
    p[(y > h * .8) & (y < h * .9)] = (35, 160, 60)
    return np.clip(np.rint(p), 0, 255).astype(np.uint8)

def gelu_tanh(x): return 0.5 * x * (1 + np.tanh(np.float32(np.sqrt(2 / np.pi)) * x * (1 + np.float32(0.044715) * x * x)))
def gelu_erf(x):
    import math
    return (0.5 * x * (1 + np.vectorize(math.erf, otypes=[np.float32])(x / np.float32(np.sqrt(2))))).astype(np.float32)

class Tower:
    def __init__(self, path):
        from gguf import GGUFReader
        from gguf.quants import dequantize
        r = GGUFReader(path); self.t = {t.name: t for t in r.tensors}; self.deq = dequantize
        m = lambda k: r.fields[k].contents()
        assert m('clip.projector_type') == 'qwen3vl_merger' and not any(m('clip.vision.is_deepstack_layers'))
        self.width, self.heads, self.depth, self.patch = m('clip.vision.embedding_length'), m('clip.vision.attention.head_count'), m('clip.vision.block_count'), m('clip.vision.patch_size')
        self.eps, self.mean, self.std = m('clip.vision.attention.layer_norm_epsilon'), np.float32(m('clip.vision.image_mean')), np.float32(m('clip.vision.image_std'))
    def w(self, name):
        t = self.t[name]; return self.deq(t.data, t.tensor_type).astype(np.float32)          # numpy order: the GGUF dims reversed
    def ln(self, x, name):
        c = x - x.mean(-1, keepdims=True); return c / np.sqrt((c * c).mean(-1, keepdims=True) + self.eps) * self.w(name + '.weight') + self.w(name + '.bias')
    def lin(self, x, name): return x @ self.w(name + '.weight').T + self.w(name + '.bias')

    def run(self, picture, exact_merger=True, keep=None):
        P, W, H = self.patch, self.width, self.heads; h, w, _ = picture.shape; rows, cols = h // P, w // P; D = W // H; out = {}
        def note(n, v):
            if keep is None or n in keep: out[n] = v.astype(np.float32)
        assert h % (2 * P) == 0 and w % (2 * P) == 0
        x = (picture.astype(np.float32) / 255 - self.mean) / self.std
        # patches in merge order: blocks of 2 x 2, row by row, inside a block row by row
        yy, xx = np.mgrid[0:rows, 0:cols]; order = (yy.reshape(rows // 2, 2, cols // 2, 2).transpose(0, 2, 1, 3).ravel(), xx.reshape(rows // 2, 2, cols // 2, 2).transpose(0, 2, 1, 3).ravel())
        patches = x.reshape(rows, P, cols, P, 3).transpose(0, 2, 4, 1, 3)[order].reshape(-1, 3 * P * P)       # [n, c, py, px]
        kernel = (self.w('v.patch_embd.weight') + self.w('v.patch_embd.weight.1')).reshape(W, -1)             # a still picture is both time slots
        x = patches @ kernel.T + self.w('v.patch_embd.bias'); note('patches', x)
        table = self.w('v.position_embd.weight'); side = int(round(len(table) ** .5)); table = table.reshape(side, side, W)
        def axis(n):          # aligned corners
            at = np.arange(n, dtype=np.float32) * (np.float32((side - 1) / (n - 1)) if n > 1 else 0); lo = np.minimum(at.astype(int), side - 1); return lo, np.minimum(lo + 1, side - 1), at - lo
        r0, r1, fr = axis(rows); c0, c1, fc = axis(cols); fr, fc = fr[:, None, None], fc[None, :, None]
        pos = (table[r0][:, c0] * (1 - fr) + table[r1][:, c0] * fr) * (1 - fc) + (table[r0][:, c1] * (1 - fr) + table[r1][:, c1] * fr) * fc
        x = x + pos[order]; note('embed', x)
        inv = np.float32(10000.0) ** (-np.arange(0, D // 2, 2, dtype=np.float32) / (D // 2))
        ang = np.concatenate([order[0][:, None] * inv, order[1][:, None] * inv], -1).astype(np.float32); cos, sin = np.cos(ang), np.sin(ang)      # [n, D / 2]: pair i is (i, i + D / 2)
        def rope(v): a, b = v[..., :D // 2], v[..., D // 2:]; return np.concatenate([a * cos - b * sin, a * sin + b * cos], -1)
        n = len(x)
        for b in range(self.depth):
            p = f'v.blk.{b}.'
            q, k, v = np.split(self.lin(self.ln(x, p + 'ln1'), p + 'attn_qkv').reshape(n, 3, H, D).transpose(1, 2, 0, 3), 3); q, k, v = rope(q[0]), rope(k[0]), v[0]
            s = q @ k.transpose(0, 2, 1) / np.float32(np.sqrt(D)); s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
            x = x + self.lin((s @ v).transpose(1, 0, 2).reshape(n, W), p + 'attn_out')
            # the file's names are llama.cpp's: whichever of the two takes the width in is the first
            up, down = (('ffn_up', 'ffn_down') if self.w(p + 'ffn_up.weight').shape[1] == W else ('ffn_down', 'ffn_up'))
            x = x + self.lin(gelu_tanh(self.lin(self.ln(x, p + 'ln2'), p + up)), p + down); note(f'block{b + 1}', x)
        x = self.ln(x, 'v.post_ln').reshape(n // 4, 4 * W); note('merged', x)
        y = self.lin((gelu_erf if exact_merger else gelu_tanh)(self.lin(x, 'mm.0')), 'mm.2'); note('out', y)
        return out

if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--mmproj', required=True); a.add_argument('--size', nargs=2, type=int, default=(256, 192)); a.add_argument('--dump'); a.add_argument('--tanh-merger', action='store_true'); a = a.parse_args()
    t = Tower(a.mmproj); s = time.time(); pic = test_picture(*a.size); o = t.run(pic, not a.tanh_merger, {'patches', 'embed', 'block1', 'block14', f'block{t.depth}', 'merged', 'out'})
    for n, v in o.items(): print(f'{n:8s} {list(v.shape)} mean {v.mean():+.5f} rms {np.sqrt((v * v).mean()):.5f} first {np.round(v[0, :4], 5)}')
    print(f'{time.time() - s:.1f} s')
    if a.dump: np.savez(a.dump, picture=pic, **o)
