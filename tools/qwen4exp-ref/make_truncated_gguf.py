"""Cut a small real-weights model out of a Qwen4 (qwen4exp) GGUF.

Keeps the embeddings, the chosen trunk blocks (renumbered 0..n-1), the head (output_hc_*, output.weight) and,
when a PLE layer is among them, the n-gram table. Per-layer metadata arrays are cut to match, the MTP block is
dropped (nextn_predict_layers = 0) unless --mtp. llama.cpp loads the result, so it is an oracle after exactly those layers,
and it is small enough to be a test fixture.

  --layers N        the first N blocks            --pick 1,3     these blocks, in this order
  --no-ple-table    drop the 11.5 GB table and the PLE layer (its ple_* tensors and the ple.* keys)
  --f32             store every weight but the PLE table as F32 (dequantized here). ggml's CPU mul_mat quantizes
                    the ACTIVATIONS to the weight's dot type (Q8_0 / Q8_K / BF16), so only an F32 file makes
                    llama.cpp a float oracle; the quantized file agrees to about 0.05 in log-probability.
  --mtp             keep the MTP block (speculative decoding) behind the chosen ones
A cut needs at least one full-attention block (llama.cpp asserts on an empty KV cache).

  python make_truncated_gguf.py --gguf <...-00001-of-00002.gguf> --pick 1,3 --f32 --out qwen4-L1-3-f32.gguf
"""
import argparse, re
import numpy as np
import gguf
from gguf import quants

ap = argparse.ArgumentParser()
ap.add_argument('--gguf', required=True); ap.add_argument('--layers', type=int); ap.add_argument('--pick')
ap.add_argument('--out', required=True); ap.add_argument('--no-ple-table', action='store_true')
ap.add_argument('--f32', action='store_true'); ap.add_argument('--mtp', action='store_true')
a = ap.parse_args()
pick = [int(x) for x in a.pick.split(',')] if a.pick else list(range(a.layers))

r0 = gguf.GGUFReader(a.gguf)
fld = lambda k: r0.get_field(k).contents() if r0.get_field(k) else None
arch = fld('general.architecture')
readers = [r0] + [gguf.GGUFReader(a.gguf.replace('-00001-of-', f'-{i + 1:05d}-of-')) for i in range(1, fld('split.count') or 1)]
n_all = fld(f'{arch}.block_count')
if a.mtp: pick.append(n_all - 1)
new_of = {old: new for new, old in enumerate(pick)}
ple_layers = fld(f'{arch}.ple.layers') or []
keep_ple = (not a.no_ple_table) and any(l in new_of for l in ple_layers)

w = gguf.GGUFWriter(a.out, arch=arch)
for f in r0.fields.values():
    k = f.name
    if k.startswith('GGUF.') or k == 'general.architecture' or k.startswith('split.'): continue
    if not keep_ple and k.startswith(f'{arch}.ple.'): continue
    vt = f.types[0]; st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    v = f.contents()
    if k == f'{arch}.block_count': v = len(pick)
    elif k == f'{arch}.nextn_predict_layers': v = int(a.mtp)
    elif k == f'{arch}.ple.layers': v = [new_of[l] for l in v if l in new_of]
    elif k == 'general.file_type' and a.f32: v = 0
    elif vt == gguf.GGUFValueType.ARRAY and len(v) == n_all and k.startswith(arch + '.'): v = [v[l] for l in pick]
    w.add_key_value(k, v, vt, sub_type=st)

blk = re.compile(r'^blk\.(\d+)\.(.*)$')
F32 = gguf.GGMLQuantizationType.F32
picked = []
for r in readers:
    for t in r.tensors:
        name = t.name
        m = blk.match(name)
        if m:
            if int(m.group(1)) not in new_of: continue
            name = f'blk.{new_of[int(m.group(1))]}.{m.group(2)}'
        is_table = name.startswith('per_layer_token_embd')
        if not keep_ple and (is_table or '.ple_' in name): continue
        to_f32 = a.f32 and not is_table and t.tensor_type != F32
        if to_f32:
            shape = tuple(int(d) for d in reversed(t.shape))
            w.add_tensor_info(name, shape, np.dtype(np.float32), int(np.prod(shape)) * 4, F32)
        else:
            w.add_tensor_info(name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
        picked.append((t, to_f32))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for t, to_f32 in picked:
    w.write_tensor_data(np.ascontiguousarray(quants.dequantize(t.data, t.tensor_type), dtype=np.float32) if to_f32 else t.data)
w.close()
print(f'{a.out}: {len(picked)} tensors, blocks {pick}, ple table {"kept" if keep_ple else "dropped"}, {"F32" if a.f32 else "file types"}')
