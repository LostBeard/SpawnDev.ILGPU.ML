"""cut_gguf.py IN OUT KEEP : a GGUF file with its first KEEP blocks; lists with a number for each block are cut too (llama-quantize --prune-layers leaves them, and llama.cpp then refuses the file)"""
import re, sys
from gguf import GGUFReader, GGUFWriter, GGUFValueType as T
src, out, keep = sys.argv[1], sys.argv[2], int(sys.argv[3]); r = GGUFReader(src); arch = r.fields['general.architecture'].contents(); blocks = r.fields[arch + '.block_count'].contents(); w = GGUFWriter(out, arch); cut = []
for f in r.fields.values():
    if f.name.startswith('GGUF.') or f.name == 'general.architecture': continue
    v, t = f.contents(), f.types[0]
    if f.name == arch + '.block_count': v = keep
    if t == T.ARRAY:
        if len(v) == 0: continue
        if f.name.startswith(arch + '.') and len(v) == blocks: v = v[:keep]; cut.append(f.name)
    w.add_key_value(f.name, v, t, sub_type=f.types[-1] if t == T.ARRAY else None)
left = [t for t in r.tensors if not (m := re.match(r'blk\.(\d+)\.', t.name)) or int(m[1]) < keep]
for t in left: w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for t in left: w.write_tensor_data(t.data)
w.close(); print(f'CUT {arch}: {keep} of {blocks} blocks, {len(left)} of {len(r.tensors)} tensors, lists: {cut}')
