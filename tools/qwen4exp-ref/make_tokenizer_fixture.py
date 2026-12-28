"""Byte-level BPE pre-tokenizer fixture: a tiny llama-arch GGUF per tokenizer.ggml.pre value with the first merges of
the real Qwen4 vocabulary, and the ids llama.cpp's own /tokenize gives for every text with THAT file. The oracle and
the test read the same bytes, so a vocabulary cut cannot hide a wrong split.

  python make_tokenizer_fixture.py --gguf <Qwen4...-00001-of-00002.gguf> --server <llama-server.exe> --out <dir>
      [--merges 6000 | 0 = the vocabulary as it is, for example that of an earlier bpe-pre.gguf]  [--pre qwen4,qwen35,...]  [--texts file.json]  [--port 8077]
Writes <out>/bpe-pre.gguf (pre = the first of --pre) and <out>/bpe-pre.expected.json {texts, ids: {pre: [[id..]..]}}.
"""
import argparse, json, os, subprocess, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import gguf

TEXTS = [
 "Hello world", "  leading and   inner   spaces  ", "tabs\tand\t\tmore\t", "line one\nline two\n\n\nline five\n", "\r\nwindows\r\n\r\nlines\r\n",
 "trailing spaces then newline   \n   indented", "\n\n  \n x", "it's we're they'll I'd IT'S WE'RE you'Ve don'T 's", "\u2019s it\u2019s curly",
 "1234567890 3.14159 1,000,000 2026-12-21 v1.2.3", "a1b22c333 x86_64 utf8", "price: $12.50!!! (50% off)??", "...!!!\n\n???\n", " .\n .\r\n",
 "for (int i = 0; i < n; i++) { sum += a[i] * 2; }", "def f(x):\n    return x ** 2  # square\n\n\nclass A:\n\tpass\n", "https://example.com/a?b=c&d=e#f",
 "caf\u00e9 na\u00efve \u00fcber \u0141\u00f3d\u017a", "cafe\u0301 decomposed n\u0303 e\u0301e\u0301", "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e", "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e0a\u0e32\u0e27\u0e42\u0e25\u0e01",
 "\u4f60\u597d\uff0c\u4e16\u754c\uff01\u8fd9\u662f\u6d4b\u8bd5\u3002", "\u3053\u3093\u306b\u3061\u306f\u4e16\u754c \u30ab\u30bf\u30ab\u30ca", "\uc548\ub155\ud558\uc138\uc694 \uc138\uacc4", "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645", "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440!",
 "\U0001f600\U0001f680 emoji \U0001f468\u200d\U0001f469\u200d\U0001f467 \U0001f1fa\U0001f1f8", "\u00a0nbsp\u00a0\u00a0x\u3000ideographic\u2003em", "\u0661\u0662\u0663 \u00bd \u00b2 \u2167", "zero\u200bwidth \ufeffbom", "a\u000bb\u000cc\u0085d\u2028e\u2029f",
 "ALLCAPS CamelCaseWord snake_case_word kebab-case-word", "\"quoted\" 'single' `code` <tag attr=\"v\">", "x=1;y=2;;z==3", "end with space ", "\n", " ", "   ", "\t\n \t", "'", "'S", " 's", "\u0301 lone mark", "a\u0301\u0302b 1\u0301 .\u0301",
 "<think>a plan</think> answer <tool_call>x</tool_call>", "a<|im_start|>b<|im_end|>", "\U0001f600hello \U0001d400\U0001d41b\U0001d7cf\U0001d7d0 \U00020000\U00020001 x\U0001f680y",
 "assistant\nThe quick brown fox jumps over the lazy dog. 42", "user\nWhat is the capital of France?",
 # joiners inside words (Persian, Devanagari) and a contraction with the long s, which K2-Horizon keeps together
 "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645 \u0646\u0645\u06cc\u200c\u062f\u0627\u0646\u0645", "\u0915\u094d\u200d\u0937\na\u200cb\nx\u200d y\na\u0301b", "it'\u017f it'\u017fx",
 # numbers in groups, words over spaces, white space in steps, a lone \\r, the scripts and ranges that single tokenizers name
 "1 12 123 1234 12345 1234567 v1234567x 12345_6 \u0661\u0662\u0663\u0664\u0665 1234\u00bd", "a b c  d e\u0301 f g\u4e16 h", "x" + " " * 9 + "y" + " " * 21 + "z" + " " * 40, "one\rtwo\r\rthree\r\n\rfour\n\r\nfive", "a.b,c!d?e(f)g|h\u2026i\u3002j\uff0ck\u3001l\u0964m\u06d4n\u060co",
 "\u3105\u3106 \u4e16\u3105\u754c \uff01\uff01\u201c\u4e16\u201d \uac00\ub098\u3131\u3132", "\u3400\u4e00\u9fa6\u9fff\uf900 \U00020000\u4e16\U00020001 \u9fa5\u9fa6x", "\u0e44\u0e17\u0e22\u0e01 \u0ea5\u0eb2\u0ea7\u0e81 \u1781\u17d2\u1798\u17c2\u179a \u1019\u103c\u1014\u103a\u1019\u102c",
 "<sentinel:12> IMGIMGABZ IMGIMGABCDEZ", "\U0001d400\U0001d41a \U00010400\U00010428 \u01bb\u01bc \u2102x \u0131\u0130", "T\u00fcrkiye'nin 'll 'LL it's Ankara'da", "/ // /\n/ -/\r\n;/ ::\n\n", "a_b __c 1_2 _ '_",
 # long white space at the end and inside, sentences that end without a space, letters with and without two cases above U+FFFF
 "x" + " " * 3, "x" + " " * 5, "x" + " " * 7, "x" + " " * 300 + "y" + " " * 600, "\u4f60\u597d\u3002\u4e16\u754c\u3002 \u4f60\u3002\u597d", "a\U00010400\U00010428b c\U0001d400\U0001d41bd \U00010400 \U0001d41b", "\U0001e900\U0001e922x \U00010570y",
]

ap = argparse.ArgumentParser()
ap.add_argument('--gguf', required=True); ap.add_argument('--server', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--merges', type=int, default=6000); ap.add_argument('--port', type=int, default=8077); ap.add_argument('--texts'); ap.add_argument('--name', default='bpe-pre')
ap.add_argument('--pre', default='qwen4,qwen35,qwen2,llama-bpe,gpt-2,smollm,gpt-4o,tekken,default,deepseek-v3,deepseek-coder,falcon,k2-horizon,tekken-num3,inkling2,seed-coder,spark2_5,flint,minicpm5,youtu,kimi-k2,deepseek-llm,bailingmoe,exaone-moe,afmoe,tiny_aya,laguna,raon,bilge,ufakzeka,poro-chat,viking,jais-2,chameleon,superbpe,zonos3')
a = ap.parse_args()
texts = json.load(open(a.texts, encoding='utf-8')) if a.texts else TEXTS
r = gguf.GGUFReader(a.gguf)
get = lambda k: r.get_field('tokenizer.ggml.' + k).contents()
tokens, types, merges = get('tokens'), get('token_type'), get('merges')
template = r.get_field('tokenizer.chat_template').contents()
if a.merges:
    ids = {t: i for i, t in enumerate(tokens)}
    merges = merges[:a.merges]
    keep = {i for i, t in enumerate(tokens) if len(t) == 1 and types[i] == 1} | {ids[m.replace(' ', '', 1)] for m in merges}
    keep |= {i for i, t in enumerate(types) if t in (3, 4)}                       # control and user-defined tokens
    # whole words only ignore_merges can reach: their two halves have no merge in this cut, the word itself is in the vocabulary
    keep |= {ids[w] for w in ('\u0120assistant', '\u0120capital', '\u0120jumps', 'CamelCase', '\u0120lazy', '\u0120indented') if w in ids}
    order = sorted(keep)
    tokens, types = [tokens[i] for i in order], [types[i] for i in order]
# The first merges of the vocabulary reach over no mark, joiner or long s, so a split that is wrong there would change nothing: a few merges that do ("a" + a mark or a joiner, that + "b", the long s + "x").
B = {b: chr(b) for b in [*range(33, 127), *range(161, 173), *range(174, 256)]}; B.update({b: chr(256 + n) for n, b in enumerate(b for b in range(256) if b not in B)})      # GPT-2's letter for each byte
# The same for numbers, words over spaces, white space and the neighbours of scripts.
for text in ('a\u200cb', 'x\u200d', 'a\u0301b', 'e\u0301', '\u017fx', '1234567', '12345_6', 'a b c', ' h', '\u4e16\u3105\u754c', '\uff01\u201c\u4e16', '\uac00\u3131', '\u9fa5\u9fa6x', '\U00020000\u4e16', '\u0e44\u0e17 \u0ea5', '\r\n\rf', '\n\nfi', '    ', 'c!d?', 'k\u3001l', '\u0964m', "'nin", '/\n/', '-/\r\n',
             '\U0001d400\U0001d41a', '\u01bb\u01bc', '\u2102x', '<sent', 'AB', 'Z I', '.b,c'):
    word = ''.join(B[b] for b in text.encode('utf-8'))
    for start in range(len(word)):                             # every part from every two halves: the merges that are there already may join the bytes in any order
        for end in range(start + 2, len(word) + 1):
            if word[start:end] not in tokens: tokens.append(word[start:end]); types.append(1)
            for cut in range(start + 1, end):
                merge = word[start:cut] + ' ' + word[cut:end]
                if merge not in merges: merges.append(merge)
print(f'{len(tokens)} tokens, {len(merges)} merges, {len(texts)} texts')

def write(path, pre):
    w = gguf.GGUFWriter(path, 'llama'); n, d = len(tokens), 32
    w.add_block_count(1); w.add_context_length(64); w.add_embedding_length(d); w.add_feed_forward_length(d); w.add_head_count(1)
    w.add_layer_norm_rms_eps(1e-5); w.add_vocab_size(n)
    w.add_tokenizer_model('gpt2'); w.add_tokenizer_pre(pre); w.add_token_list(tokens); w.add_token_types(types); w.add_token_merges(merges)
    w.add_add_bos_token(False); w.add_eos_token_id(tokens.index('<|im_end|>'))
    if template: w.add_chat_template(template)
    z = lambda *s: np.zeros(s, np.float16)
    w.add_tensor('token_embd.weight', z(n, d)); w.add_tensor('output_norm.weight', np.ones(d, np.float32))
    for k in ('attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down'): w.add_tensor(f'blk.0.{k}.weight', z(d, d))
    for k in ('attn_norm', 'ffn_norm'): w.add_tensor(f'blk.0.{k}.weight', np.ones(d, np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def post(port, path, body):
    q = urllib.request.Request(f'http://127.0.0.1:{port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(q, timeout=20))

CHATS = [  # rendered by the model's own template (/apply-template), then tokenized with special tokens
 {'messages': [{'role': 'user', 'content': 'What is the capital of France?'}]},
 {'messages': [{'role': 'user', 'content': 'Hi'}], 'chat_template_kwargs': {'enable_thinking': False}},
 {'messages': [{'role': 'system', 'content': 'You are terse.'}, {'role': 'user', 'content': 'Name a color.\n'},
   {'role': 'assistant', 'content': ' Blue. ', 'reasoning_content': 'The user wants a color.\n'}, {'role': 'user', 'content': 'Another?'}]},
 {'messages': [{'role': 'user', 'content': 'a'}, {'role': 'assistant', 'content': 'b'}, {'role': 'user', 'content': 'c'}], 'chat_template_kwargs': {'enable_thinking': False}},
 {'messages': [{'role': 'system', 'content': 'Use tools.'}, {'role': 'user', 'content': 'Weather in Paris?'}],
  'tools': [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Weather of a city', 'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]},
 {'messages': [{'role': 'user', 'content': 'Weather?'}, {'role': 'tool', 'content': '{"temp": 12}'}]},
]

def run(job):
    """ids per text for one pre-tokenizer (and the chat prompts for the first), from its own server process and port."""
    n, pre, tmp = job
    path = os.path.join(tmp, pre + '.gguf'); write(path, pre); port = a.port + n
    p = subprocess.Popen([a.server, '-m', path, '--port', str(port), '--device', 'none', '-ngl', '0', '-c', '64', '-t', '1', '--jinja', '--no-warmup'],
                         stdout=subprocess.DEVNULL, stderr=open(path + '.log', 'w'))
    try:
        for _ in range(160):
            if p.poll() is not None: raise RuntimeError(f'{pre}: llama-server exited\n' + open(path + '.log', errors='replace').read()[-1500:])
            try: urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1); break
            except OSError: time.sleep(0.25)
        ids = [post(port, '/tokenize', {'content': t, 'add_special': False, 'parse_special': False})['tokens'] for t in texts]
        chats = []
        if n == 0 and template:
            for c in CHATS:
                prompt = post(port, '/apply-template', c)['prompt']
                chats.append({**c, 'prompt': prompt, 'ids': post(port, '/tokenize', {'content': prompt, 'add_special': False, 'parse_special': True})['tokens']})
        return pre, ids, chats
    finally:
        p.kill(); p.wait()

pres = a.pre.split(',')
os.makedirs(a.out, exist_ok=True)
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, ThreadPoolExecutor(4) as pool:
    done = list(pool.map(run, [(n, pre, tmp) for n, pre in enumerate(pres)]))
for pre, ids, chats in done: print(pre, sum(map(len, ids)), 'ids', len(chats), 'chats')
write(os.path.join(a.out, a.name + '.gguf'), pres[0])
json.dump({'texts': texts, 'ids': {pre: ids for pre, ids, _ in done}, 'chats': done[0][2]}, open(os.path.join(a.out, a.name + '.expected.json'), 'w'), separators=(',', ':'))
