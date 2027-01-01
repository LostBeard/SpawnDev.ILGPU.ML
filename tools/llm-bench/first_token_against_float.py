"""How far llama.cpp itself is from llama.cpp in float: the questions and pictures of a reference (test-models/qwen35-pictures.expected.json, made with the weights written out as float) put to Unsloth's llama-server with the quantized file.
The first token's log-probabilities against the reference's best hundred, rms: the number the test Qwen35Pictures_AnswersAsLlamaCpp computes for our kernels. TJ, 2026-12-31: our quality may be llama.cpp's, never lower; this says what llama.cpp's is.

    py -3.13 -X utf8 tools/llm-bench/first_token_against_float.py <model.gguf> <mmproj.gguf> [expected.json] [more arguments for llama-server]
"""
import base64, json, math, struct, subprocess, sys, time, urllib.request, zlib
sys.path.insert(0, __file__.replace('\\', '/').rsplit('/', 1)[0]); from against_the_bar import SERVER, ask, bar_version, free_port, with_cuda
model, tower = sys.argv[1:3]; expected = json.load(open(sys.argv[3] if len(sys.argv) > 3 else 'SpawnDev.ILGPU.ML.Demo/wwwroot/test-models/qwen35-pictures.expected.json', encoding='utf-8')); device = with_cuda(SERVER)


def png(p):
    w, h, rgb = p['width'], p['height'], zlib.decompress(base64.b64decode(p['rgb'])); part = lambda kind, data: struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    return b'\x89PNG\r\n\x1a\n' + part(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + part(b'IDAT', zlib.compress(b''.join(b'\0' + rgb[y * w * 3:(y + 1) * w * 3] for y in range(h)))) + part(b'IEND', b'')


pictures = {n: 'data:image/png;base64,' + base64.b64encode(png(p)).decode() for n, p in expected['pictures'].items()}; port = free_port()
server = subprocess.Popen([SERVER, '-m', model, '--mmproj', tower, '--port', str(port), '-ngl', '99', '-c', '4096', '-np', '1', '--jinja', *sys.argv[4:]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(240):
        try:
            if ask(port, '/health').get('status') == 'ok': break
        except Exception: time.sleep(.5)
    print(bar_version(SERVER), '|', device)
    for c in expected['cases']:
        content = [{'type': 'image_url', 'image_url': {'url': pictures[p]}} for p in c['pictures']] + [{'type': 'text', 'text': c['question']}]
        a = ask(port, '/v1/chat/completions', {'messages': [{'role': 'user', 'content': content}], 'temperature': 0, 'max_tokens': len(c['tokens']), 'logprobs': True, 'top_logprobs': 5000, 'chat_template_kwargs': {'enable_thinking': False}, 'cache_prompt': False})
        got = {t['id']: t['logprob'] for t in a['choices'][0]['logprobs']['content'][0]['top_logprobs']}; first = {int(k): v for k, v in c['first'].items()}; there = [k for k in first if k in got]
        print(f"{c['name']}: {math.sqrt(sum((got[k] - first[k]) ** 2 for k in there) / len(there)):.4f} rms over {len(there)} of {len(first)}; prompt {a['usage']['prompt_tokens']} tokens, reference {c['prompt_tokens']}; the same text: {a['choices'][0]['message']['content'].strip() == c['text'].strip()}")
finally:
    server.kill(); server.wait()
