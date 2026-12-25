"""Tokenizer fixture for vocabularies that are not byte-level: Gemma 4's (a list of merges, every score the same) and Gemma 3's (SentencePiece scores, runs of spaces as user-defined pieces).
Both real vocabularies cut to their first merges / best pieces; the ids are what llama.cpp's own /tokenize gives with THAT file, and Hugging Face's tokenizers (Gemma 4) and sentencepiece (Gemma 3)
must give the same: where they do not, the text is printed and left out.

  python make_gemma_tokenizer_fixture.py --gemma4 <gemma-4 .gguf> --gemma3 <gemma-3 .gguf> --server <llama-server.exe> --out <dir>
Only the head of a file is read (metadata), so the first 15 to 30 MB are enough. Writes <out>/gemma4-pieces.gguf, <out>/gemma3-pieces.gguf and <out>/gemma-pieces.expected.json {texts, ids: {gemma4: [[id..]..], gemma3: ..}}.
"""
import argparse, ast, json, os, struct, subprocess, sys, tempfile, time, urllib.request
import numpy as np
import gguf
sys.stdout.reconfigure(encoding='utf-8')

ap = argparse.ArgumentParser()
for k in ('gemma4', 'gemma3', 'server', 'out'): ap.add_argument('--' + k, required=True)
ap.add_argument('--merges', type=int, default=12000); ap.add_argument('--pieces', type=int, default=6000); ap.add_argument('--port', type=int, default=8078); a = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
TEXTS = next(ast.literal_eval(n.value) for n in ast.parse(open(os.path.join(here, 'make_tokenizer_fixture.py'), encoding='utf-8').read()).body if isinstance(n, ast.Assign) and n.targets[0].id == 'TEXTS')
TEXTS = [t for t in TEXTS if '<|im_' not in t] + [
 "Hello  world", "two  three   four    five     and eight        spaces", " one leading", "  two leading", "   three leading", "ends with two  ", "\n  \n    \n", "a \n b  \n  c",
 "public static async Task<int> RunAsync(Tensors tensors, CancellationToken token = default)\n{\n    if (tensors.Count == 0)\n        return -1;        // nothing to do\n\n    foreach (var t in tensors)\n    {\n        await session.ReleaseAsync(t);\n    }\n    return tensors.Count;\n}\n",
 "class InferenceSession(Disposable):\n    \"\"\"Runs a model.\"\"\"\n\n    def __init__(self, path, *, layers=12):\n        self.path = path\n        self.layers = [Layer(i) for i in range(layers)]\n\n    def run(self, inputs):\n        for layer in self.layers:\n            inputs = layer(inputs)\n        return inputs\n",
 "{\n  \"name\": \"tensor\",\n  \"shape\": [\n    1,\n    3,\n    224\n  ],\n  \"nested\": {\n    \"values\": {\n      \"mean\": 0.485,\n      \"std\": 0.229\n    }\n  }\n}\n",
 "| Name      | Size   |\n|-----------|--------|\n| resnet    |  25 MB |\n| mobilenet |   3 MB |\n", "<table>\n  <tr>\n    <td>one</td>\n  </tr>\n</table>\n<b>bold</b><br><h1>Title</h1>",
 "Die Messwerte zeigen, dass die Berechnung der Aufmerksamkeit den gr\u00f6\u00dften Teil der Zeit braucht.", "Les poids sont lus une seule fois, puis gard\u00e9s en m\u00e9moire.", "SponsorsOnly StoppableTransposedTensors GLSLBeard ggufcsharp",
 "The Tensors class is IDisposable; each kernel's buffers are returned to the pool when the last reader has finished.",
]
CHARS = {c for t in TEXTS for c in t if ord(c) < 0x3000} | {chr(c) for c in range(32, 127)} | {'\u2581', '\n', '\t'}      # CJK, Hangul and pictures are left without pieces of their own: they become bytes

def head(path):
    """the metadata of a GGUF file, also of one that ends after it"""
    f = open(path, 'rb'); assert f.read(4) == b'GGUF'; _, _, n = struct.unpack('<IQQ', f.read(20))
    fm = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    text = lambda: f.read(struct.unpack('<Q', f.read(8))[0])
    def value(t):
        if t == 8: return text()
        if t == 9: et, m = struct.unpack('<IQ', f.read(12)); return list(struct.unpack(f'<{m}{fm[et]}', f.read(m * struct.calcsize(fm[et])))) if et in fm else [value(et) for _ in range(m)]
        return struct.unpack('<' + fm[t], f.read(struct.calcsize(fm[t])))[0]
    d = {}
    for _ in range(n): k = text().decode(); t, = struct.unpack('<I', f.read(4)); d[k.removeprefix('tokenizer.ggml.')] = value(t)
    d['tokens'] = [t.decode('utf-8', 'replace') for t in d['tokens']]; return d

def cut(path):
    d = head(path); tokens, types, scores = d['tokens'], d['token_type'], d['scores']; ids = {t: i for i, t in enumerate(tokens)}; merges = [m.decode() for m in d.get('merges', [])][:a.merges]
    keep = {i for i, t in enumerate(types) if t in (2, 4, 6)} | {i for i, t in enumerate(tokens) if types[i] == 1 and len(t) == 1 and t in CHARS} | set(range(8)) | {ids[t] for t in ('<start_of_turn>', '<end_of_turn>', '<|turn>', '<turn|>') if t in ids}
    if merges: keep |= {ids[p] for m in merges for p in (m.replace(' ', '', 1), *m.split(' ', 1))}
    else: keep |= set(sorted((i for i, t in enumerate(types) if t == 1), key=lambda i: -scores[i])[:a.pieces])
    order = sorted(keep); place = {o: n for n, o in enumerate(order)}
    return dict(model=d['model'].decode(), tokens=[tokens[i] for i in order], types=[types[i] for i in order], scores=[scores[i] for i in order], merges=merges, **{k: place[d[k + '_token_id']] for k in ('bos', 'unknown')}, eos=place[ids['<eos>']])

def write(path, v, weights=True):       # llama.cpp loads no file without weights; the fixture is the same metadata without them
    w = gguf.GGUFWriter(path, 'llama'); n, d = len(v['tokens']), 32
    w.add_block_count(1); w.add_context_length(64); w.add_embedding_length(d); w.add_feed_forward_length(d); w.add_head_count(1); w.add_layer_norm_rms_eps(1e-5); w.add_vocab_size(n)
    w.add_tokenizer_model(v['model']); w.add_token_list(v['tokens']); w.add_token_types(v['types']); w.add_token_scores(v['scores'])
    if v['merges']: w.add_token_merges(v['merges'])
    w.add_add_bos_token(False); w.add_add_space_prefix(False); w.add_bos_token_id(v['bos']); w.add_eos_token_id(v['eos']); w.add_unk_token_id(v['unknown'])
    if not weights: w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close(); return
    z = lambda *s: np.zeros(s, np.float16); w.add_tensor('token_embd.weight', z(n, d)); w.add_tensor('output_norm.weight', np.ones(d, np.float32))
    for k in ('attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down'): w.add_tensor(f'blk.0.{k}.weight', z(d, d))
    for k in ('attn_norm', 'ffn_norm'): w.add_tensor(f'blk.0.{k}.weight', np.ones(d, np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def llama(path, port):
    p = subprocess.Popen([a.server, '-m', path, '--port', str(port), '--device', 'none', '-ngl', '0', '-c', '64', '-t', '1', '--no-warmup'], stdout=subprocess.DEVNULL, stderr=open(path + '.log', 'w'))
    try:
        for _ in range(160):
            if p.poll() is not None: raise RuntimeError('llama-server exited\n' + open(path + '.log', errors='replace').read()[-1500:])
            try: urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1); break
            except OSError: time.sleep(0.25)
        def ids(t): return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/tokenize', json.dumps({'content': t, 'add_special': False, 'parse_special': False}).encode(), {'Content-Type': 'application/json'}), timeout=20))['tokens']
        return [ids(t) for t in TEXTS]
    finally: p.kill(); p.wait()

def hugging_face(v):
    from tokenizers import Tokenizer, AddedToken, models, normalizers
    t = Tokenizer(models.BPE(vocab={p: i for i, p in enumerate(v['tokens'])}, merges=[tuple(m.split(' ', 1)) for m in v['merges']], unk_token='<unk>', fuse_unk=True, byte_fallback=True)); t.normalizer = normalizers.Replace(' ', '\u2581')
    t.add_tokens([AddedToken(p, normalized=False, special=False) for p, k in zip(v['tokens'], v['types']) if k == 4]); return [t.encode(x, add_special_tokens=False).ids for x in TEXTS]

def sentencepiece(v):
    import sentencepiece; from sentencepiece import sentencepiece_model_pb2 as pb
    m = pb.ModelProto()
    for i, (p, s, k) in enumerate(zip(v['tokens'], v['scores'], v['types'])): m.pieces.add(piece=p.replace(' ', '\u2581') if k == 4 else p, score=s, type=2 if i == v['unknown'] else k)
    m.trainer_spec.model_type = 2; m.trainer_spec.vocab_size = len(v['tokens']); m.trainer_spec.byte_fallback = True; m.trainer_spec.unk_id = v['unknown']; m.trainer_spec.bos_id = v['bos']; m.trainer_spec.eos_id = v['eos']
    m.normalizer_spec.name = 'identity'; m.normalizer_spec.add_dummy_prefix = False; m.normalizer_spec.remove_extra_whitespaces = False; m.normalizer_spec.escape_whitespaces = True
    s = sentencepiece.SentencePieceProcessor(model_proto=m.SerializeToString()); return [s.encode(x) for x in TEXTS]

os.makedirs(a.out, exist_ok=True); expected = {}; drop = set()
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    for n, (name, source, other) in enumerate((('gemma4', a.gemma4, hugging_face), ('gemma3', a.gemma3, sentencepiece))):
        v = cut(source); path = os.path.join(a.out, name + '-pieces.gguf'); write(path, v, False); work = os.path.join(tmp, name + '.gguf'); write(work, v); one, two = llama(work, a.port + n), other(v); expected[name] = one
        print(name, len(v['tokens']), 'pieces', len(v['merges']), 'merges', sum(map(len, one)), 'ids', os.path.getsize(path), 'bytes')
        for i, (x, y) in enumerate(zip(one, two)):
            if x != y: drop.add(i); print('  differs:', repr(TEXTS[i])[:90], '\n    llama.cpp', [v['tokens'][k] for k in x][:40], '\n    the other', [v['tokens'][k] for k in y][:40])
keep = [i for i in range(len(TEXTS)) if i not in drop]; print(len(keep), 'texts kept of', len(TEXTS))
json.dump({'texts': [TEXTS[i] for i in keep], 'ids': {k: [e[i] for i in keep] for k, e in expected.items()}}, open(os.path.join(a.out, 'gemma-pieces.expected.json'), 'w'), separators=(',', ':'))
