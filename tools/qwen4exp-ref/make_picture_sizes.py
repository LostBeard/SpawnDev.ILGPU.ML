"""Expected values for Qwen3Vision_Resize_* tests: torchvision's bicubic resize with antialiasing, which is what the original's processor calls, and transformers' smart_resize (read from its source file, so that
nothing here is from memory). Not Pillow: version 13 goes down first or across first, whichever costs less, and up to 8 levels lie between the two orders; torchvision and llama.cpp always go across first.
Usage: python make_picture_sizes.py <image_processing_qwen2_vl.py of transformers> <out folder>   -> qwen3vision-resize.expected.json
"""
import sys, os, json, base64, math
import numpy as np
import torch, torchvision.transforms.v2.functional as F
import ast
src = open(sys.argv[1], encoding='utf-8').read(); f = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'smart_resize')
ns = {'math': math}; exec(ast.get_source_segment(src, f), ns); smart = ns['smart_resize']
rng = np.random.default_rng(7); w, h = 90, 70; y, x = np.mgrid[0:h, 0:w]
pic = np.clip(np.stack([x * 2.8, y * 3.6, 128 + 127 * np.sin(x / 5) * np.cos(y / 7)], -1) + rng.integers(-40, 41, (h, w, 3)), 0, 255).astype(np.uint8); pic[20:40, 30:33] = 0; pic[50:52, :] = 255
out = [dict(width=a, height=b, rgb=base64.b64encode(F.resize(torch.from_numpy(pic.copy()).permute(2, 0, 1), [b, a], interpolation=F.InterpolationMode.BICUBIC, antialias=True).permute(1, 2, 0).numpy().tobytes()).decode()) for a, b in ((32, 32), (64, 96), (160, 64), (90, 32))]
sizes = []
for a, b in [(640, 480), (1920, 1080), (4000, 3000), (12000, 9000), (100, 100), (31, 17), (14, 2800), (2800, 14), (10, 2000), (48, 1000), (80, 1000), (112, 1000), (257, 255), (256, 256), (2048, 2048), (2064, 2064), (5000, 40), (333, 777)]:
    for lo, hi in ((65536, 4194304), (65536, 16777216)): r = smart(b, a, factor=32, min_pixels=lo, max_pixels=hi); sizes.append([a, b, lo, hi, r[1], r[0]])
json.dump(dict(width=w, height=h, rgb=base64.b64encode(pic.tobytes()).decode(), resized=out, sizes=sizes), open(os.path.join(sys.argv[2], 'qwen3vision-resize.expected.json'), 'w')); print(len(sizes), 'sizes', sizes[::2])
