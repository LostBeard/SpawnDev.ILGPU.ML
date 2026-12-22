"""Split a GGUF into several files with gguf-py's own writer (the llama.cpp project's implementation of the split
format), so the C# split loader is tested against files it did not write itself.

  python split_gguf.py --gguf <model.gguf> --out <stem> --max-tensors 40     -> <stem>-00001-of-0000N.gguf ...
"""
import argparse
import gguf

ap = argparse.ArgumentParser()
ap.add_argument('--gguf', required=True); ap.add_argument('--out', required=True); ap.add_argument('--max-tensors', type=int, required=True)
a = ap.parse_args()
r = gguf.GGUFReader(a.gguf)
w = gguf.GGUFWriter(a.out + '.gguf', arch=r.get_field('general.architecture').contents(), split_max_tensors=a.max_tensors)
for f in r.fields.values():
    if f.name.startswith('GGUF.') or f.name == 'general.architecture': continue
    vt = f.types[0]
    w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
for t in r.tensors:
    w.add_tensor(t.name, t.data, raw_shape=t.data.shape, raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
